"""Conservative compute planning; this module never launches workloads."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, hmac, json
from typing import Any
SCHEMA="dreamco.buddy_envelope.v1"
@dataclass(frozen=True)
class Device:
    device_id: str
    backend: str
    memory_bytes: int
    available: bool
    verified: bool
    supports_training: bool = False
@dataclass(frozen=True)
class ComputeRequest:
    task: str
    minimum_memory_bytes: int
    requires_training: bool = False
    allow_cloud: bool = False
    max_estimated_cost_usd: float = 0.0
@dataclass(frozen=True)
class ComputePlan:
    status: str
    selected_device_id: str | None
    backend: str | None
    reason: str
    requires_human_approval: bool = True
    execution_started: bool = False
    estimated_cost_usd: float = 0.0
@dataclass(frozen=True)
class BuddyEnvelope:
    task_id: str
    target_repository: str
    objective: str
    issued_at: str
    inputs: dict[str,Any]
    signature: str=""
    schema: str=SCHEMA
def _canonical(e: BuddyEnvelope)->bytes:
    d=asdict(e);d.pop("signature",None);return json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def sign_envelope(e:BuddyEnvelope,key:bytes)->BuddyEnvelope:
    if not key: raise ValueError("HMAC key is required")
    return BuddyEnvelope(**{**asdict(e),"signature":hmac.new(key,_canonical(e),hashlib.sha256).hexdigest()})
def verify_envelope(e:BuddyEnvelope,key:bytes,repository:str)->bool:
    if not key or e.schema!=SCHEMA or e.target_repository!=repository:return False
    return hmac.compare_digest(hmac.new(key,_canonical(e),hashlib.sha256).hexdigest(),e.signature)
def plan_compute(request:ComputeRequest,devices:list[Device])->ComputePlan:
    if request.minimum_memory_bytes<=0 or request.max_estimated_cost_usd<0:
        return ComputePlan("BLOCKED_INVALID_REQUEST",None,None,"Memory and cost limits must be non-negative and memory must be positive.")
    eligible=[d for d in devices if d.available and d.verified and d.memory_bytes>=request.minimum_memory_bytes and (not request.requires_training or d.supports_training) and d.backend.lower()!="cloud"]
    if eligible:
        chosen=min(eligible,key=lambda d:(d.memory_bytes,d.device_id))
        return ComputePlan("READY_FOR_APPROVAL",chosen.device_id,chosen.backend,"Verified local device meets the declared memory and task requirements.")
    if request.allow_cloud:
        return ComputePlan("BLOCKED_CLOUD_APPROVAL_REQUIRED",None,None,"No verified local device fits; cloud execution requires a separate provider, data-residency, and spending approval.")
    return ComputePlan("BLOCKED_NO_VERIFIED_DEVICE",None,None,"No verified local device satisfies the declared requirements.")
