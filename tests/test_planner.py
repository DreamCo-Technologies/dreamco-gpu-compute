import unittest
from dreamco_gpu_compute.planner import Device,ComputeRequest,plan_compute,BuddyEnvelope,sign_envelope,verify_envelope
class ComputePlannerTests(unittest.TestCase):
    def test_selects_smallest_verified_local_device_that_fits(self):
        devices=[Device("cpu","cpu",16,True,True,True),Device("gpu","cuda",64,True,True,True),Device("unknown","metal",128,True,False,True)]
        plan=plan_compute(ComputeRequest("training",32,True),devices)
        self.assertEqual(plan.selected_device_id,"gpu");self.assertFalse(plan.execution_started);self.assertTrue(plan.requires_human_approval)
    def test_unverified_or_unavailable_devices_never_selected(self):
        devices=[Device("u","cuda",128,True,False,True),Device("off","metal",128,False,True,True)]
        self.assertEqual(plan_compute(ComputeRequest("inference",8),devices).status,"BLOCKED_NO_VERIFIED_DEVICE")
    def test_cloud_requires_separate_approval(self):
        p=plan_compute(ComputeRequest("training",64,True,True,0),[])
        self.assertEqual(p.status,"BLOCKED_CLOUD_APPROVAL_REQUIRED");self.assertIsNone(p.backend)
    def test_hmac_envelope_is_bound_to_repository(self):
        e=BuddyEnvelope("t","DreamCo-Technologies/dreamco-gpu-compute","preflight","2026-12-03T00:00:00Z",{})
        signed=sign_envelope(e,b"key");self.assertTrue(verify_envelope(signed,b"key","DreamCo-Technologies/dreamco-gpu-compute"))
        self.assertFalse(verify_envelope(signed,b"wrong","DreamCo-Technologies/dreamco-gpu-compute"))
if __name__=="__main__":unittest.main()
