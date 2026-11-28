import pytest
import imaging.sugar as mod

CASES = [
    ("sgr_skeleton_norm", (1,)),
    ("sgr_lut_current", (1,)),
    ("sgr_hdr_merge", (1,)),
    ("sgr_crack_thickness", (1,)),
    ("sgr_frame_order", (1,)),
    ("sgr_temp_batch", (1,)),
    ("load_sugar", (1,)),
    ("build_sugar", (1,)),
    ("render_sugar", (1,)),
    ("validate_sugar", (1,)),
    ("metrics_sugar", (1,)),
    ("audit_sugar", (1,)),
    ("fallback_sugar", (1,)),
    ("determinism_sugar", (1,)),
    ("replay_sugar", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
