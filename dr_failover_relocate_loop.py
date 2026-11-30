#!/usr/bin/env python3
"""
Run Failover / Relocate cycles on a set of DRPCs, one DRPC at a time.

One iteration runs the actions given with --actions (default failover,relocate).
Each action is completed on all the DRPCs, one DRPC after the other, before the
next action starts. Every action moves the workload from the current primary to
the other cluster, so the default sequence is:

    1. Failover  on every DRPC : current primary -> secondary
    2. Relocate  on every DRPC : secondary       -> original primary

Other sequences: failover | relocate | relocate,failover | failover,failover |
relocate,relocate. With an odd number of actions the workload ends the iteration
on the other cluster and the next iteration starts from there.

--actions random on its own picks a new sequence for every iteration: one or two
actions, each failover or relocate (e.g. iteration 1: failover, iteration 2:
relocate,failover, iteration 3: relocate). Together with other items, e.g.
random,random, every 'random' item is a single failover or relocate. Random
choices are made once per iteration, so all DRPCs get the same actions. Use
--seed to repeat a run.

Before each action the script verifies that
    * the DRPC is PeerReady and its progression is Completed
    * status.lastGroupSyncTime is within 3 x the DRPolicy schedulingInterval
      (same rule as dr_helpers.verify_last_group_sync_time)

Supported workloads:
    * discovered apps (DRPC with spec.protectedNamespaces): label selector, recipe
      and VMs protected from the Fleet Virtualization page, see below
    * ApplicationSet and Subscription apps (DRPC without protectedNamespaces).
      Use namespace/name, e.g. openshift-gitops/<appset>-<placement>-drpc for an
      ApplicationSet or <app-namespace>/<drpc> for a Subscription. Ramen removes
      the workload from the old primary, so nothing is deleted by the script. It
      waits for progression Completed and then checks the pods, VMs and PVCs of the
      application namespace (annotation drplacementcontrol.ramendr.openshift.io/
      app-namespace, else the DRPC namespace; PVCs limited by spec.pvcSelector).

For discovered apps (DRPC with spec.protectedNamespaces, normally in
openshift-dr-ops) the script waits for progression WaitOnUserToCleanUp and then
deletes the workload on the old primary. If the progression goes straight to
Completed (automatic VM cleanup) it only verifies that the old primary is clean.
The resources to delete are found from the DRPC itself, no kustomize directory
is needed:
    * label selector apps: protected namespaces + pvcSelector + kubeObjectSelector
    * VMs protected from the ACM Fleet Virtualization page (standalone, shared or
      granular): VM names from any recipeParameters key containing "vm" (for
      example PROTECTED_VMS). Without such names, or without any selector, all VMs
      of the protected namespaces are used. For each VM only its own PVCs are
      removed, other VMs in the namespace are never touched.
Only VMs, Deployments and PVCs are ever deleted, every one by name and logged.

Every check / action is retried every --retry-interval seconds for up to
--retry-timeout seconds. If it still fails the run stops and a summary is
printed (exit code 1).

The script only needs the ``oc`` binary and kubeconfigs of the hub and of the
two managed clusters. It does not depend on ocs-ci config or pytest.

Example:
    python scripts/python/dr_failover_relocate_loop.py \\
        --hub-kubeconfig /path/hub/auth/kubeconfig \\
        --c1-kubeconfig /path/c1/auth/kubeconfig \\
        --c2-kubeconfig /path/c2/auth/kubeconfig \\
        --drpc busybox-1 --drpc busybox-2 \\
        --iterations 10
"""

import argparse
import base64
import json
import logging
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

DR_OPS_NAMESPACE = "openshift-dr-ops"

ACTION_FAILOVER = "Failover"
ACTION_RELOCATE = "Relocate"

PHASE_FAILEDOVER = "FailedOver"
PHASE_RELOCATED = "Relocated"
PHASE_RELOCATING = "Relocating"

PROGRESSION_COMPLETED = "Completed"
PROGRESSION_WAIT_FOR_CLEANUP = "WaitOnUserToCleanUp"

SYNC_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
SYNC_TIME_INTERVAL_MULTIPLIER = 3
INTERVAL_UNIT_IN_MINUTES = {"s": 1 / 60, "m": 1, "h": 60, "d": 1440}

VM_KIND = "virtualmachine.kubevirt.io"
# Label the Fleet Virtualization page puts on VMs and PVCs of one protection; its
# value is the protection name listed in the K8S_RESOURCE_SELECTOR recipe parameter
VM_PROTECTION_LABEL = "ramendr.openshift.io/k8s-resource-selector"
VM_LABEL_PARAM = "K8S_RESOURCE_SELECTOR"

# Workload types detected from the DRPC
MODE_VM = "vm"
MODE_SELECTOR = "selector"
MODE_RECIPE = "recipe"
# ApplicationSet / Subscription apps, Ramen cleans the old primary by itself
MODE_MANAGED = "managed"
# Ramen sets it on the DRPC to the namespace the application runs in
APP_NAMESPACE_ANNOTATION = "drplacementcontrol.ramendr.openshift.io/app-namespace"

# Counts compared between the baseline and the target cluster after each action
COUNT_KEYS = ("pods_ready", "vms_total", "vms_running", "pvcs_bound")

# Only these kinds are ever removed from the old primary, nothing else.
# Workload kinds are matched with kubeObjectSelector, PVCs with pvcSelector.
# Pods go away with their Deployment/VM, DataVolumes with their VM.
WORKLOAD_KINDS = [VM_KIND, "deployment"]
PVC_KINDS = ["pvc"]

OC_COMMAND_TIMEOUT = 300

logger = logging.getLogger("dr_loop")


class OcError(Exception):
    """oc command failed"""


class StepError(Exception):
    """A step failed even after all retries"""


class FatalError(StepError):
    """A problem that retrying cannot fix (wrong configuration); never retried"""


def as_list(value):
    """
    Returns:
        list: value as a list. recipeParameters values are lists or plain strings
    """
    return [value] if isinstance(value, str) else list(value or [])


def oc(kubeconfig, *args, check=True):
    """
    Run an oc command against the cluster of the given kubeconfig

    Args:
        kubeconfig (str): Path of the kubeconfig
        *args (str): oc arguments
        check (bool): Raise OcError on non zero return code

    Returns:
        str: stdout of the command

    """
    cmd = ["oc", "--kubeconfig", kubeconfig, *args]
    logger.debug("Running: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=OC_COMMAND_TIMEOUT
    )
    if check and proc.returncode != 0:
        raise OcError(f"'{' '.join(args)}' failed: {proc.stderr.strip()}")
    return proc.stdout


def oc_json(kubeconfig, *args):
    """
    Run an oc command with -o json and return parsed output
    """
    return json.loads(oc(kubeconfig, *args, "-o", "json"))


def with_retry(description, func, timeout, interval):
    """
    Call func until it returns without exception

    Args:
        description (str): What is being done, used for logging
        func (callable): Function to call. Must raise on failure
        timeout (int): Total time in seconds to keep retrying
        interval (int): Seconds to wait between attempts

    Returns:
        Return value of func

    Raises:
        StepError: If func still fails after the timeout

    """
    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            return func()
        except FatalError:
            raise
        except Exception as ex:  # noqa: B902 - any failure is retried
            if time.monotonic() + interval > deadline:
                raise StepError(
                    f"{description} failed after {attempt} attempt(s): {ex}"
                ) from ex
            logger.warning(
                "%s not successful (attempt %d): %s. Retrying in %ds",
                description,
                attempt,
                ex,
                interval,
            )
            time.sleep(interval)


def parse_interval_minutes(interval):
    """
    Convert DRPolicy schedulingInterval (e.g. '5m', '1h') to minutes

    Args:
        interval (str): schedulingInterval value

    Returns:
        float: Interval in minutes

    """
    unit = interval[-1]
    if unit not in INTERVAL_UNIT_IN_MINUTES:
        raise ValueError(f"Unsupported schedulingInterval '{interval}'")
    return int(interval[:-1]) * INTERVAL_UNIT_IN_MINUTES[unit]


def selector_to_string(selector):
    """
    Convert a Kubernetes label selector to an 'oc -l' string

    Args:
        selector (dict): Selector with matchLabels and/or matchExpressions

    Returns:
        str: Label selector string, empty if the selector is empty

    """
    if not selector:
        return ""
    parts = [f"{k}={v}" for k, v in sorted((selector.get("matchLabels") or {}).items())]
    for expr in selector.get("matchExpressions") or []:
        key = expr["key"]
        operator = expr["operator"]
        values = ",".join(expr.get("values") or [])
        if operator == "In":
            parts.append(f"{key} in ({values})")
        elif operator == "NotIn":
            parts.append(f"{key} notin ({values})")
        elif operator == "Exists":
            parts.append(key)
        elif operator == "DoesNotExist":
            parts.append(f"!{key}")
        else:
            raise ValueError(f"Unsupported selector operator '{operator}'")
    return ",".join(parts)


def get_cluster_name(kubeconfig):
    """
    Get ACM managed cluster name of a managed cluster from its klusterlet secret
    """
    encoded = oc(
        kubeconfig,
        "get",
        "secret",
        "hub-kubeconfig-secret",
        "-n",
        "open-cluster-management-agent",
        "-o",
        "jsonpath={.data.cluster-name}",
    ).strip()
    if not encoded:
        raise OcError(f"Could not detect managed cluster name for {kubeconfig}")
    return base64.b64decode(encoded).decode()


class DrpcRunner:
    """
    Runs Failover / Relocate on a single DRPC
    """

    def __init__(
        self,
        namespace,
        name,
        hub_kubeconfig,
        cluster_kubeconfigs,
        opts,
        verified_clusters=(),
    ):
        """
        Args:
            namespace (str): DRPC namespace
            name (str): DRPC name
            hub_kubeconfig (str): Hub kubeconfig
            cluster_kubeconfigs (dict): Managed cluster name -> kubeconfig
            opts (argparse.Namespace): Parsed options (retry_timeout, retry_interval)
            verified_clusters (iterable): Clusters whose name can be re-read from
                their kubeconfig, used to re-verify identity before cleanup

        """
        self.namespace = namespace
        self.name = name
        self.hub = hub_kubeconfig
        self.clusters = cluster_kubeconfigs
        self.verified_clusters = set(verified_clusters)
        self.baseline = None
        self.recipe_selectors = None
        self.timeout = opts.retry_timeout
        self.interval = opts.retry_interval
        self.tag = f"[{namespace}/{name}]"

    # ---- DRPC read helpers -------------------------------------------------

    def get(self):
        """
        Returns:
            dict: Current DRPC
        """
        return oc_json(self.hub, "get", "drpc", self.name, "-n", self.namespace)

    @staticmethod
    def is_discovered(drpc):
        """
        Discovered apps DRPCs protect namespaces directly
        """
        return bool(drpc["spec"].get("protectedNamespaces"))

    @staticmethod
    def get_primary(drpc):
        """
        Current primary cluster, same logic as dr_helpers.get_current_primary_cluster_name
        """
        spec = drpc["spec"]
        if spec.get("action") == ACTION_FAILOVER:
            return spec["failoverCluster"]
        return spec["preferredCluster"]

    def get_policy(self, drpc):
        """
        Returns:
            dict: DRPolicy of the DRPC
        """
        return oc_json(self.hub, "get", "drpolicy", drpc["spec"]["drPolicyRef"]["name"])

    def get_secondary(self, drpc, primary):
        """
        Returns:
            str: Cluster of the DRPolicy which is not the primary
        """
        for cluster in self.get_policy(drpc)["spec"]["drClusters"]:
            if cluster != primary:
                return cluster
        raise StepError("Secondary cluster not found in DRPolicy")

    def kubeconfig_of(self, cluster, verify=False):
        """
        Args:
            cluster (str): Managed cluster name
            verify (bool): Confirm the kubeconfig really belongs to the cluster.
                Used before any command that deletes or inspects workload so a
                swapped kubeconfig can never hit the wrong cluster.

        Returns:
            str: kubeconfig of a managed cluster
        """
        if cluster not in self.clusters:
            raise StepError(
                f"No kubeconfig for cluster '{cluster}', known: {list(self.clusters)}"
            )
        kubeconfig = self.clusters[cluster]
        if verify and cluster in self.verified_clusters:
            actual = get_cluster_name(kubeconfig)
            if actual != cluster:
                raise StepError(
                    f"Kubeconfig {kubeconfig} belongs to cluster '{actual}', "
                    f"expected '{cluster}'"
                )
        return kubeconfig

    # ---- checks ------------------------------------------------------------

    def check_ready_for_action(self):
        """
        DRPC must be PeerReady, progression Completed, lastGroupSyncTime fresh
        (same rule as dr_helpers.verify_last_group_sync_time)
        """
        drpc = self.get()
        status = drpc.get("status", {})
        peer_ready = [
            c for c in status.get("conditions", []) if c.get("type") == "PeerReady"
        ]
        if not peer_ready or peer_ready[0].get("status") != "True":
            raise StepError("PeerReady condition is not True")
        if status.get("progression") != PROGRESSION_COMPLETED:
            raise StepError(
                f"Progression is '{status.get('progression')}', expected "
                f"'{PROGRESSION_COMPLETED}'"
            )
        last_sync = status.get("lastGroupSyncTime")
        if not last_sync:
            raise StepError("lastGroupSyncTime is not set yet")
        interval = parse_interval_minutes(
            self.get_policy(drpc)["spec"]["schedulingInterval"]
        )
        last_sync_dt = datetime.strptime(last_sync, SYNC_TIME_FORMAT).replace(
            tzinfo=timezone.utc
        )
        minutes_since = (datetime.now(timezone.utc) - last_sync_dt).total_seconds() / 60
        logger.info(
            "%s lastGroupSyncTime=%s, %.1f min ago (limit %.1f min)",
            self.tag,
            last_sync,
            minutes_since,
            SYNC_TIME_INTERVAL_MULTIPLIER * interval,
        )
        if minutes_since >= SYNC_TIME_INTERVAL_MULTIPLIER * interval:
            raise StepError(
                f"lastGroupSyncTime is {minutes_since:.1f} min old, exceeds "
                f"{SYNC_TIME_INTERVAL_MULTIPLIER}x schedulingInterval"
            )

    def check_phase(self, *phases):
        """
        Raise if DRPC phase is not one of the expected ones
        """
        current = self.get().get("status", {}).get("phase")
        if current not in phases:
            raise StepError(f"Phase is '{current}', expected one of {phases}")

    def check_started(self, before):
        """
        Raise until the DRPC controller has picked up the patched spec

        Args:
            before (dict): generation and actionStartTime from before the patch
        """
        drpc = self.get()
        generation = drpc["metadata"].get("generation", 0)
        status = drpc.get("status", {})
        if generation <= before["generation"]:
            raise StepError("DRPC spec was not changed by the patch")
        if status.get("observedGeneration", 0) < generation:
            raise StepError("DRPC controller has not observed the new spec yet")
        start = status.get("actionStartTime")
        if before["start"] and start == before["start"]:
            raise StepError("actionStartTime was not updated yet")

    def check_cleanup_state(self):
        """
        Returns:
            str: Progression, which is WaitOnUserToCleanUp when the old primary has
                to be cleaned by the user, or Completed when the cluster already
                cleaned itself (automatic VM cleanup)
        """
        current = self.get().get("status", {}).get("progression")
        if current not in (PROGRESSION_WAIT_FOR_CLEANUP, PROGRESSION_COMPLETED):
            raise StepError(
                f"Progression is '{current}', expected "
                f"'{PROGRESSION_WAIT_FOR_CLEANUP}' or '{PROGRESSION_COMPLETED}'"
            )
        return current

    def check_progression(self, progression):
        """
        Raise if DRPC progression is not the expected one
        """
        current = self.get().get("status", {}).get("progression")
        if current != progression:
            raise StepError(f"Progression is '{current}', expected '{progression}'")

    # ---- actions -----------------------------------------------------------

    def patch_action(self, params):
        """
        Patch the DRPC spec with the given params
        """
        oc(
            self.hub,
            "patch",
            "drpc",
            self.name,
            "-n",
            self.namespace,
            "--type",
            "merge",
            "-p",
            json.dumps({"spec": params}),
        )

    def list_resources(self, kubeconfig, namespace, kind, ref):
        """
        Args:
            ref (list): oc arguments that select the resources, either
                ['-l', selector] or a list of resource names

        Returns:
            list: Names of existing resources of a kind. Empty if the kind does
                not exist on the cluster (e.g. no CNV)
        """
        try:
            out = oc(
                kubeconfig,
                "get",
                kind,
                "-n",
                namespace,
                *ref,
                "--ignore-not-found",
                "-o",
                "name",
            )
        except OcError as ex:
            if "doesn't have a resource type" in str(ex):
                return []
            raise
        return out.split()

    def delete_resources(self, kubeconfig, namespace, kind, ref):
        """
        Delete resources of a kind, same flags as
        dr_helpers.do_discovered_apps_cleanup. Resources are deleted one by one
        and logged, so every VM/Deployment/PVC is visible in the log and one
        failing delete cannot hide the others. A label selector is first resolved
        to the names of the existing resources.

        Args:
            ref (list): oc arguments that select the resources, either
                ['-l', selector] or a list of resource names
        """
        if ref and ref[0] == "-l":
            ref = [
                name.split("/", 1)[1]
                for name in self.list_resources(kubeconfig, namespace, kind, ref)
            ]
        for selection in [[name] for name in ref]:
            logger.info(
                "%s Deleting %s %s in namespace %s",
                self.tag,
                kind,
                " ".join(selection),
                namespace,
            )
            try:
                oc(
                    kubeconfig,
                    "delete",
                    kind,
                    "-n",
                    namespace,
                    *selection,
                    "--wait=false",
                    "--ignore-not-found",
                    "--force",
                )
            except OcError as ex:
                if "doesn't have a resource type" not in str(ex):
                    raise

    @staticmethod
    def get_own_selectors(drpc):
        """
        Returns:
            tuple: (object_selector, pvc_selector) label selector strings from the
                DRPC itself, or None if it has none. If only one of them is set it
                is used for both.
        """
        spec = drpc["spec"]
        pvc_selector = selector_to_string(spec.get("pvcSelector"))
        object_selector = selector_to_string(
            (spec.get("kubeObjectProtection") or {}).get("kubeObjectSelector")
        )
        if not pvc_selector and not object_selector:
            return None
        return object_selector or pvc_selector, pvc_selector or object_selector

    def get_selectors(self, drpc):
        """
        Returns:
            tuple: (object_selector, pvc_selector) of the discovered app, from the
                DRPC or, for recipe based DRPCs, from the recipe (see
                load_recipe_selectors)
        """
        selectors = self.get_own_selectors(drpc) or self.recipe_selectors
        if not selectors:
            raise FatalError(
                "DRPC has no pvcSelector/kubeObjectSelector and no recipe "
                "selectors were loaded, cannot discover workload resources"
            )
        return selectors

    @staticmethod
    def get_recipe_ref(drpc):
        """
        Returns:
            dict: recipeRef (name, namespace) of the DRPC, or None
        """
        return (drpc["spec"].get("kubeObjectProtection") or {}).get("recipeRef")

    @staticmethod
    def get_recipe_params(drpc):
        """
        Returns:
            dict: recipeParameters of the DRPC
        """
        spec = drpc["spec"]
        params = {}
        params.update(spec.get("recipeParameters") or {})
        params.update(
            (spec.get("kubeObjectProtection") or {}).get("recipeParameters") or {}
        )
        return params

    def load_recipe_selectors(self, kubeconfig, drpc):
        """
        For recipe based DRPCs (pvcSelector is empty) the labels of the workload
        are in the Recipe: groups[].labelSelector for the kube objects and
        volumes.labelSelector for the PVCs. Values like $NAME are replaced with
        the DRPC recipeParameters.

        Returns:
            tuple: (object_selector, pvc_selector) label selector strings
        """
        ref = self.get_recipe_ref(drpc)
        params = self.get_recipe_params(drpc)
        recipe = oc_json(
            kubeconfig,
            "get",
            "recipe.ramendr.openshift.io",
            ref["name"],
            "-n",
            ref["namespace"],
        )["spec"]

        def to_string(selector):
            selector = json.loads(json.dumps(selector))
            for expr in selector.get("matchExpressions") or []:
                values = []
                for value in expr.get("values") or []:
                    if isinstance(value, str) and value.startswith("$"):
                        values += as_list(params.get(value[1:], value))
                    else:
                        values.append(value)
                expr["values"] = values
            return selector_to_string(selector)

        groups = recipe.get("groups") or []
        object_selectors = {
            to_string(group["labelSelector"])
            for group in groups
            if group.get("labelSelector")
        }
        volumes = recipe.get("volumes") or {}
        volumes = volumes if isinstance(volumes, list) else [volumes]
        pvc_selectors = {
            to_string(volume["labelSelector"])
            for volume in volumes
            if volume.get("labelSelector")
        }
        if len(object_selectors) > 1 or len(pvc_selectors) > 1:
            raise FatalError(
                f"Recipe {ref['name']} has several different label selectors, "
                f"not supported: {sorted(object_selectors | pvc_selectors)}"
            )
        object_selector = next(iter(object_selectors), "")
        pvc_selector = next(iter(pvc_selectors), "")
        if not object_selector and not pvc_selector:
            raise FatalError(
                f"Recipe {ref['name']} has no label selectors, cannot discover "
                "workload resources"
            )
        return object_selector or pvc_selector, pvc_selector or object_selector

    @staticmethod
    def get_vm_params(drpc):
        """
        VMs protected from the ACM Fleet Virtualization page (standalone, shared
        or granular per VM) are described by the recipe parameters, e.g.

            PROTECTED_VMS: [vm-a, vm-b]
            K8S_RESOURCE_SELECTOR: [<protection name>]
            PVC_RESOURCE_SELECTOR: [<protection name>]

        The protection name is the value of the VM_PROTECTION_LABEL label that the
        UI puts on the VMs and PVCs of that protection. Several DRPCs can protect
        different VMs in the same namespace.

        Returns:
            dict: 'configured' (bool, any VM related recipe parameter exists),
                'names' (list of VM names from any key containing 'vm') and
                'labels' (list of protection label values)
        """
        params = DrpcRunner.get_recipe_params(drpc)
        vm_keys = [key for key in params if "vm" in key.lower()]
        names = [name for key in vm_keys for name in as_list(params[key])]
        labels = as_list(params.get(VM_LABEL_PARAM))
        return {
            "configured": bool(vm_keys) or VM_LABEL_PARAM in params,
            "names": names,
            "labels": labels,
        }

    def get_mode(self, drpc):
        """
        Detect what kind of workload the DRPC protects

        Returns:
            str: MODE_MANAGED for ApplicationSet/Subscription DRPCs (no
                protectedNamespaces), MODE_VM for VMs protected from the Fleet
                Virtualization page
                (VM recipeParameters), MODE_SELECTOR when the DRPC has
                pvcSelector/kubeObjectSelector, MODE_RECIPE for other recipe based
                DRPCs. A DRPC with none of these is treated as MODE_VM and uses
                all VMs of the protected namespaces.
        """
        if not self.is_discovered(drpc):
            return MODE_MANAGED
        if self.get_vm_params(drpc)["configured"]:
            return MODE_VM
        if self.get_own_selectors(drpc):
            return MODE_SELECTOR
        if self.get_recipe_ref(drpc):
            return MODE_RECIPE
        return MODE_VM

    def get_items(self, kubeconfig, namespace, kind, selector=""):
        """
        Returns:
            list: Resource dicts of a kind, optionally matching the selector.
                Empty if the kind does not exist on the cluster (e.g. no CNV)
        """
        args = ["-l", selector] if selector else []
        try:
            return oc_json(kubeconfig, "get", kind, "-n", namespace, *args).get(
                "items", []
            )
        except OcError as ex:
            if "doesn't have a resource type" in str(ex):
                return []
            raise

    def resolve_vm_scope(self, kubeconfig, drpc):
        """
        Find the VMs of this DRPC and the disks they use on a cluster

        The VMs are, in order of preference:
            1. the names in the PROTECTED_VMS style recipe parameter
            2. the VMs labelled with the protection name (K8S_RESOURCE_SELECTOR)
            3. all VMs of the protected namespaces
        PVCs are the ones used by those VMs plus the PVCs the DRPC reports as
        protected (status.resourceConditions.resourceMeta.protectedpvcs) that exist
        in the namespace. Resources carrying the protection label of a different
        protection are never accepted, so VMs of another DRPC in the same
        namespace are not touched.

        Returns:
            dict: namespace -> {'vms': [...], 'dvs': [...], 'pvcs': [...]}
        """
        vm_params = self.get_vm_params(drpc)
        wanted, labels = vm_params["names"], vm_params["labels"]
        protected_pvcs = set(
            drpc.get("status", {})
            .get("resourceConditions", {})
            .get("resourceMeta", {})
            .get("protectedpvcs")
            or []
        )

        def check_label(item, description):
            value = (item["metadata"].get("labels") or {}).get(VM_PROTECTION_LABEL)
            if labels and value and value not in labels:
                raise FatalError(
                    f"{description} has {VM_PROTECTION_LABEL}={value}, which is not "
                    f"one of this DRPC's protections {labels}"
                )
            if labels and not value:
                logger.warning(
                    "%s %s has no %s label", self.tag, description, VM_PROTECTION_LABEL
                )

        scope = {}
        found = set()
        for ns in drpc["spec"]["protectedNamespaces"]:
            vms, dvs, pvcs = [], [], []
            for vm in self.get_items(kubeconfig, ns, VM_KIND):
                name = vm["metadata"]["name"]
                if wanted:
                    if name not in wanted:
                        continue
                    check_label(vm, f"VM {ns}/{name}")
                elif labels:
                    value = (vm["metadata"].get("labels") or {}).get(VM_PROTECTION_LABEL)
                    if value not in labels:
                        continue
                vms.append(name)
                found.add(name)
                volumes = vm["spec"]["template"]["spec"].get("volumes") or []
                for volume in volumes:
                    if "dataVolume" in volume:
                        dvs.append(volume["dataVolume"]["name"])
                    elif "persistentVolumeClaim" in volume:
                        pvcs.append(volume["persistentVolumeClaim"]["claimName"])
                for template in vm["spec"].get("dataVolumeTemplates") or []:
                    dvs.append(template["metadata"]["name"])
            if not vms:
                continue
            pvc_names = set(pvcs + dvs)
            for pvc in self.get_items(kubeconfig, ns, "pvc"):
                name = pvc["metadata"]["name"]
                if name in pvc_names or name in protected_pvcs:
                    check_label(pvc, f"PVC {ns}/{name}")
                    pvc_names.add(name)
            scope[ns] = {
                "vms": vms,
                "dvs": sorted(set(dvs)),
                "pvcs": sorted(pvc_names),
            }
        missing = set(wanted) - found
        if missing:
            raise StepError(f"Protected VMs not found: {sorted(missing)}")
        if not scope:
            raise StepError("No VMs found for this DRPC")
        return scope

    @staticmethod
    def new_snapshot():
        return {
            "pods_ready": 0,
            "vms_total": 0,
            "vms_running": 0,
            "pvcs_bound": 0,
            "unhealthy": [],
        }

    def add_pods(self, snap, kubeconfig, ns, selector):
        """
        Add pods matching the selector to the snapshot. Completed pods are ignored.
        """
        for pod in self.get_items(kubeconfig, ns, "pod", selector):
            status = pod.get("status", {})
            if status.get("phase") == "Succeeded":
                continue
            containers = status.get("containerStatuses") or []
            if status.get("phase") == "Running" and all(
                c.get("ready") for c in containers
            ):
                snap["pods_ready"] += 1
            else:
                snap["unhealthy"].append(f"{ns}/pod/{pod['metadata']['name']}")

    @staticmethod
    def vm_is_running(vm):
        status = vm.get("status", {})
        return status.get("printableStatus") == "Running" or bool(status.get("ready"))

    def get_snapshot_scope(self, drpc):
        """
        Returns:
            tuple: (namespaces, object_selector, pvc_selector) to look at for pods,
                VMs and PVCs of the application. ApplicationSet/Subscription apps
                use all pods/VMs of the application namespace and the pvcSelector
                of the DRPC for PVCs.
        """
        if not self.is_discovered(drpc):
            annotations = drpc["metadata"].get("annotations") or {}
            namespace = annotations.get(APP_NAMESPACE_ANNOTATION) or self.namespace
            return (
                [namespace],
                "",
                selector_to_string(drpc["spec"].get("pvcSelector")),
            )
        object_selector, pvc_selector = self.get_selectors(drpc)
        return drpc["spec"]["protectedNamespaces"], object_selector, pvc_selector

    def snapshot_workload(self, kubeconfig, drpc):
        """
        Collect pods, VMs and PVCs of a label selector based discovered app, or of
        an ApplicationSet/Subscription app

        Returns:
            dict: Counts of healthy resources and names of unhealthy ones
        """
        namespaces, object_selector, pvc_selector = self.get_snapshot_scope(drpc)
        snap = self.new_snapshot()
        for ns in namespaces:
            self.add_pods(snap, kubeconfig, ns, object_selector)
            for vm in self.get_items(kubeconfig, ns, VM_KIND, object_selector):
                snap["vms_total"] += 1
                if self.vm_is_running(vm):
                    snap["vms_running"] += 1
                else:
                    snap["unhealthy"].append(f"{ns}/vm/{vm['metadata']['name']}")
            for pvc in self.get_items(kubeconfig, ns, "pvc", pvc_selector):
                if pvc.get("status", {}).get("phase") == "Bound":
                    snap["pvcs_bound"] += 1
                else:
                    snap["unhealthy"].append(f"{ns}/pvc/{pvc['metadata']['name']}")
        return snap

    def snapshot_vm_workload(self, kubeconfig, scope):
        """
        Collect the VMs, their PVCs and virt-launcher pods listed in the scope

        Returns:
            dict: Counts of healthy resources and names of unhealthy or missing ones
        """
        snap = self.new_snapshot()
        for ns, resources in scope.items():
            vms = {
                vm["metadata"]["name"]: vm
                for vm in self.get_items(kubeconfig, ns, VM_KIND)
            }
            for name in resources["vms"]:
                if name not in vms:
                    snap["unhealthy"].append(f"{ns}/vm/{name} missing")
                    continue
                snap["vms_total"] += 1
                if self.vm_is_running(vms[name]):
                    snap["vms_running"] += 1
                else:
                    snap["unhealthy"].append(f"{ns}/vm/{name}")
            pvcs = {
                pvc["metadata"]["name"]: pvc
                for pvc in self.get_items(kubeconfig, ns, "pvc")
            }
            for name in resources["pvcs"]:
                if name not in pvcs:
                    snap["unhealthy"].append(f"{ns}/pvc/{name} missing")
                elif pvcs[name].get("status", {}).get("phase") == "Bound":
                    snap["pvcs_bound"] += 1
                else:
                    snap["unhealthy"].append(f"{ns}/pvc/{name}")
            self.add_pods(
                snap,
                kubeconfig,
                ns,
                f"vm.kubevirt.io/name in ({','.join(resources['vms'])})",
            )
        return snap

    def take_baseline(self, cluster):
        """
        Record the healthy workload on the cluster the DRPC runs on, before the
        first action. Later actions must recreate exactly this on the target.
        """
        drpc = self.get()

        mode = self.get_mode(drpc)
        logger.info("%s Detected workload type: %s", self.tag, mode)

        def healthy_snapshot():
            kubeconfig = self.kubeconfig_of(cluster, verify=True)
            if mode == MODE_VM:
                scope = self.resolve_vm_scope(kubeconfig, drpc)
                snap = self.snapshot_vm_workload(kubeconfig, scope)
                snap["vm_scope"] = scope
            else:
                if mode == MODE_RECIPE and not self.recipe_selectors:
                    self.recipe_selectors = self.load_recipe_selectors(
                        kubeconfig, drpc
                    )
                    logger.info(
                        "%s Selectors from recipe (objects, pvcs): %s",
                        self.tag,
                        self.recipe_selectors,
                    )
                snap = self.snapshot_workload(kubeconfig, drpc)
            if snap["unhealthy"]:
                raise StepError(
                    f"Workload not healthy on {cluster}: {snap['unhealthy']}"
                )
            if not any(snap[key] for key in COUNT_KEYS):
                raise StepError(f"No workload resources found on {cluster}")
            return snap

        self.baseline = with_retry(
            f"{self.tag} Baseline of workload on {cluster}",
            healthy_snapshot,
            self.timeout,
            self.interval,
        )
        logger.info("%s Workload baseline on %s: %s", self.tag, cluster, self.baseline)

    def check_workload(self, cluster):
        """
        All pods, VMs and PVCs of the baseline must exist and be healthy on cluster
        """
        if not self.baseline:
            raise StepError("Workload baseline was not taken")
        kubeconfig = self.kubeconfig_of(cluster, verify=True)
        scope = self.baseline.get("vm_scope")
        if scope:
            snap = self.snapshot_vm_workload(kubeconfig, scope)
        else:
            snap = self.snapshot_workload(kubeconfig, self.get())
        problems = []
        if snap["unhealthy"]:
            problems.append(f"unhealthy: {snap['unhealthy']}")
        for key in COUNT_KEYS:
            if snap[key] != self.baseline[key]:
                problems.append(f"{key}={snap[key]} (expected {self.baseline[key]})")
        if problems:
            raise StepError(
                f"Workload on {cluster} is incomplete: {'; '.join(problems)}"
            )
        logger.info("%s Workload on %s matches baseline: %s", self.tag, cluster, snap)

    def get_cleanup_targets(self, drpc):
        """
        Returns:
            list: Stages, each a list of (namespace, kind, ref) to remove from the
                old primary. A stage is deleted and verified gone before the next
                one starts: first the VMs/workloads, then the disks, so PVCs are
                not left Terminating behind a running pod.
                Only VMs, Deployments and PVCs are ever deleted.
                VM protected DRPCs use the exact VMs/PVCs recorded in the
                baseline, so other VMs of the namespace are never touched.
                Others use the DRPC label selectors.
        """
        scope = (self.baseline or {}).get("vm_scope")
        if scope:
            stages = [
                [
                    (ns, kind, resources[key])
                    for ns, resources in scope.items()
                    if resources[key]
                ]
                for kind, key in ((VM_KIND, "vms"), ("pvc", "pvcs"))
            ]
            return [stage for stage in stages if stage]
        object_selector, pvc_selector = self.get_selectors(drpc)
        return [
            [
                (ns, kind, ["-l", selector])
                for ns in drpc["spec"]["protectedNamespaces"]
                for kind in kinds
            ]
            for kinds, selector in (
                (WORKLOAD_KINDS, object_selector),
                (PVC_KINDS, pvc_selector),
            )
        ]

    def cleanup_old_primary(self, drpc, old_primary, target, delete=True):
        """
        Delete the discovered app resources from the old primary and verify they
        are gone.

        Every oc command carries an explicit --kubeconfig, so nothing depends on or
        changes the current oc context. Before deleting, the kubeconfig is checked
        to really belong to old_primary, and old_primary must not be the target.

        Args:
            delete (bool): False when the cluster cleans up by itself (automatic
                VM cleanup); only verify that everything is gone
        """
        if old_primary == target or old_primary == self.get_primary(self.get()):
            raise StepError(
                f"Refusing cleanup: {old_primary} is the cluster the workload runs on"
            )
        stages = self.get_cleanup_targets(drpc)
        kubeconfig = self.kubeconfig_of(old_primary, verify=True)

        def delete_stage(stage):
            for ns, kind, ref in stage:
                self.delete_resources(kubeconfig, ns, kind, ref)

        def describe_left(ns, name):
            # Show why a resource is still there, e.g. Terminating with finalizers
            try:
                info = oc(
                    kubeconfig,
                    "get",
                    name,
                    "-n",
                    ns,
                    "--ignore-not-found",
                    "-o",
                    "jsonpath={.metadata.deletionTimestamp} {.metadata.finalizers}",
                ).strip()
            except OcError:
                info = ""
            return f"{ns}/{name} (deletionTimestamp/finalizers: {info or 'none'})"

        def verify_stage(stage):
            left = []
            for ns, kind, ref in stage:
                left += [
                    describe_left(ns, r)
                    for r in self.list_resources(kubeconfig, ns, kind, ref)
                ]
            if left:
                raise StepError(f"Resources still present on {old_primary}: {left}")

        if delete:
            logger.info(
                "%s Cleaning up workload on old primary %s in %d stage(s)",
                self.tag,
                old_primary,
                len(stages),
            )
        else:
            logger.info(
                "%s Verifying automatic cleanup on old primary %s",
                self.tag,
                old_primary,
            )
            stages = [[target for stage in stages for target in stage]]
        for number, stage in enumerate(stages, start=1):
            if delete:
                with_retry(
                    f"{self.tag} Delete workload on {old_primary}, stage {number}",
                    lambda stage=stage: delete_stage(stage),
                    self.timeout,
                    self.interval,
                )
            with_retry(
                f"{self.tag} Deletion of workload on {old_primary}, stage {number}",
                lambda stage=stage: verify_stage(stage),
                self.timeout,
                self.interval,
            )

    def run_action(self, action, target):
        """
        Perform Failover or Relocate to the target cluster

        Args:
            action (str): ACTION_FAILOVER or ACTION_RELOCATE
            target (str): Cluster the workload must run on after the action

        Returns:
            str: The cluster the workload ran on before the action

        """

        def retry(description, func):
            return with_retry(
                f"{self.tag} {description}", func, self.timeout, self.interval
            )

        retry("Pre-action checks", self.check_ready_for_action)
        drpc = self.get()
        discovered = self.is_discovered(drpc)
        old_primary = self.get_primary(drpc)

        if action == ACTION_FAILOVER:
            params = {"action": action, "failoverCluster": target}
            if discovered:
                params["preferredCluster"] = old_primary
            expected_phase = PHASE_FAILEDOVER
        else:
            params = {"action": action, "preferredCluster": target}
            if discovered:
                params["failoverCluster"] = old_primary
            # discovered apps stay in Relocating until the old primary is cleaned
            # up (by the user, or automatically for VMs which skips Relocating)
            expected_phase = (
                (PHASE_RELOCATING, PHASE_RELOCATED) if discovered else PHASE_RELOCATED
            )

        logger.info("%s Initiating %s %s -> %s", self.tag, action, old_primary, target)
        before = {
            "generation": drpc["metadata"].get("generation", 0),
            "start": drpc.get("status", {}).get("actionStartTime"),
        }
        retry(f"{action} patch", lambda: self.patch_action(params))
        # Repeating the same action (failover,failover or relocate,relocate) leaves
        # the old phase/progression in place, so first wait until the DRPC has seen
        # the new request.
        retry("Wait for DRPC to start the action", lambda: self.check_started(before))
        phases = (
            expected_phase if isinstance(expected_phase, tuple) else (expected_phase,)
        )
        retry(f"Wait for phase {phases}", lambda: self.check_phase(*phases))

        if discovered:
            progression = retry(
                "Wait for cleanup request or completion", self.check_cleanup_state
            )
            self.cleanup_old_primary(
                self.get(),
                old_primary,
                target,
                delete=progression == PROGRESSION_WAIT_FOR_CLEANUP,
            )

        retry(
            f"Wait for progression {PROGRESSION_COMPLETED}",
            lambda: self.check_progression(PROGRESSION_COMPLETED),
        )
        if discovered and action == ACTION_RELOCATE:
            retry(
                f"Wait for phase {PHASE_RELOCATED}",
                lambda: self.check_phase(PHASE_RELOCATED),
            )
        retry(
            f"Verify workload pods/VMs/PVCs on {target}",
            lambda: self.check_workload(target),
        )
        logger.info("%s %s to %s completed", self.tag, action, target)
        return old_primary

    def run_step(self, action):
        """
        Run one action. It moves the workload from the current primary to the
        other cluster, Failover is the unplanned flavour and Relocate the planned
        one. The workload baseline is taken before the very first action.

        Args:
            action (str): ACTION_FAILOVER or ACTION_RELOCATE

        Returns:
            dict: Result of the step (drpc, action, target, status, error, duration)
        """
        start = time.monotonic()
        result = {
            "drpc": f"{self.namespace}/{self.name}",
            "action": action,
            "target": "-",
            "status": "PASS",
            "error": "",
        }
        try:
            drpc = self.get()
            primary = self.get_primary(drpc)
            if not self.baseline:
                result["action"] = "Baseline"
                self.take_baseline(primary)
                result["action"] = action
            target = self.get_secondary(drpc, primary)
            result["target"] = target
            self.run_action(action, target)
        except Exception as ex:  # noqa: B902 - reported in summary
            result["status"] = "FAIL"
            result["error"] = str(ex)
        result["duration"] = time.monotonic() - start
        return result


def parse_drpc_arg(value, default_namespace):
    """
    Returns:
        tuple: (namespace, name) from 'name' or 'namespace/name'
    """
    if "/" in value:
        namespace, name = value.split("/", 1)
        return namespace, name
    return default_namespace, value


def print_summary(records):
    """
    Print result of every action performed
    """
    logger.info("=" * 100)
    logger.info("SUMMARY")
    logger.info("=" * 100)
    logger.info(
        "%-5s %-35s %-10s %-25s %-6s %-9s", "ITER", "DRPC", "ACTION", "TARGET", "RESULT", "DURATION"
    )
    for rec in records:
        logger.info(
            "%-5s %-35s %-10s %-25s %-6s %7.0fs",
            rec["iteration"],
            rec["drpc"],
            rec["action"],
            rec["target"],
            rec["status"],
            rec["duration"],
        )
        if rec["error"]:
            logger.info("      error: %s", rec["error"])
    passed = sum(1 for r in records if r["status"] == "PASS")
    logger.info("Actions passed: %d, failed: %d", passed, len(records) - passed)


def parse_actions(value):
    """
    Args:
        value (str): Comma separated failover, relocate or random

    Returns:
        list: Lower case action names, as given

    Raises:
        argparse.ArgumentTypeError: On an unknown action
    """
    actions = [item.strip().lower() for item in value.split(",") if item.strip()]
    for action in actions:
        if action not in ("failover", "relocate", "random"):
            raise argparse.ArgumentTypeError(
                f"Unknown action '{action}', use failover, relocate or random"
            )
    if not actions:
        raise argparse.ArgumentTypeError("At least one action is required")
    return actions


def resolve_actions(actions, rng):
    """
    Returns:
        list: ACTION_FAILOVER / ACTION_RELOCATE for each item, 'random' items are
            picked with rng. A lone 'random' gives one or two random actions.
    """
    names = {"failover": ACTION_FAILOVER, "relocate": ACTION_RELOCATE}
    if actions == ["random"]:
        actions = ["random"] * rng.choice((1, 2))
    return [
        names[rng.choice(("failover", "relocate"))] if a == "random" else names[a]
        for a in actions
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Failover / Relocate loops on DRPCs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hub-kubeconfig", required=True)
    parser.add_argument("--c1-kubeconfig", required=True)
    parser.add_argument("--c2-kubeconfig", required=True)
    parser.add_argument(
        "--c1-name", help="ACM name of cluster 1 (auto detected if omitted)"
    )
    parser.add_argument(
        "--c2-name", help="ACM name of cluster 2 (auto detected if omitted)"
    )
    parser.add_argument(
        "--drpc",
        action="append",
        required=True,
        help="DRPC name or namespace/name. Repeat the option or use commas for "
        "multiple DRPCs. ApplicationSet DRPCs live in openshift-gitops, Subscription "
        "DRPCs in the application namespace, so give those as namespace/name",
    )
    parser.add_argument(
        "--drpc-namespace",
        default=DR_OPS_NAMESPACE,
        help="Namespace for DRPCs given without namespace",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--actions",
        type=parse_actions,
        default=parse_actions("failover,relocate"),
        help="Comma separated actions run in order in every iteration, each "
        "failover, relocate or random. Every action moves the workload to the "
        "other cluster. Examples: failover,relocate | relocate,failover | "
        "failover | relocate | failover,failover | relocate,relocate | random "
        "(a new random sequence of 1 or 2 actions in every iteration) | "
        "random,random (exactly 2 random actions)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for 'random' actions, to repeat a run (logged when not given)",
    )
    parser.add_argument(
        "--retry-timeout",
        type=int,
        default=3600,
        help="Seconds to keep retrying a failed check/action before stopping",
    )
    parser.add_argument("--retry-interval", type=int, default=30)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    opts = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if opts.debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    clusters = {}
    verified = set()
    for kubeconfig, given_name in (
        (opts.c1_kubeconfig, opts.c1_name),
        (opts.c2_kubeconfig, opts.c2_name),
    ):
        try:
            detected = get_cluster_name(kubeconfig)
        except OcError as ex:
            if not given_name:
                logger.error("Cannot detect cluster name, use --cN-name: %s", ex)
                return 1
            logger.warning(
                "Cannot verify that %s is cluster '%s': %s", kubeconfig, given_name, ex
            )
            name = given_name
        else:
            if given_name and given_name != detected:
                logger.error(
                    "%s belongs to cluster '%s', not '%s'",
                    kubeconfig,
                    detected,
                    given_name,
                )
                return 1
            name = detected
            verified.add(name)
        clusters[name] = kubeconfig
    if len(clusters) != 2:
        logger.error("--c1-kubeconfig and --c2-kubeconfig point to the same cluster")
        return 1
    logger.info("Managed clusters: %s", list(clusters))

    drpc_args = [d.strip() for item in opts.drpc for d in item.split(",") if d.strip()]
    runners = [
        DrpcRunner(
            *parse_drpc_arg(d, opts.drpc_namespace),
            opts.hub_kubeconfig,
            clusters,
            opts,
            verified_clusters=verified,
        )
        for d in drpc_args
    ]

    seed = opts.seed if opts.seed is not None else random.SystemRandom().randrange(10**9)
    rng = random.Random(seed)
    logger.info(
        "Actions per iteration: %s%s",
        ",".join(opts.actions),
        f" (random seed {seed})" if "random" in opts.actions else "",
    )

    # Each action is completed on all DRPCs (one after the other) before the next
    # action of the iteration starts.
    records = []
    failed = False
    try:
        for iteration in range(1, opts.iterations + 1):
            actions = resolve_actions(opts.actions, rng)
            logger.info(
                "===== Iteration %d/%d, actions: %s =====",
                iteration,
                opts.iterations,
                ",".join(actions),
            )
            for step, action in enumerate(actions, start=1):
                logger.info(
                    "----- Iteration %d/%d, step %d/%d: %s on %d DRPC(s) -----",
                    iteration,
                    opts.iterations,
                    step,
                    len(actions),
                    action,
                    len(runners),
                )
                for runner in runners:
                    result = runner.run_step(action)
                    result["iteration"] = iteration
                    records.append(result)
                    if result["status"] == "FAIL":
                        failed = True
                        break
                if failed:
                    break
            if failed:
                break
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        failed = True
    finally:
        print_summary(records)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
