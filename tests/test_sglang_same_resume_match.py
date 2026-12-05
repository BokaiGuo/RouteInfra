from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_same_resume_match import COUNTS, LENGTHS, TRIALS, assess


def test_match_requires_same_prompt_and_two_reproduced_mechanisms():
    a, small, large = {}, {}, {}
    for t in TRIALS:
        for i, length in enumerate(LENGTHS):
            shared = dict(prompt=[37000 + t * 32 + i * 8, length], lag_ms=0,
                          output_digest="token", h2d_bytes=0)
            k = f"b-{length}-{t}"
            large[k] = shared | dict(queue_ms=1, release_ms=15)
            small[k] = large[k] | dict(release_ms=21, h2d_bytes=2**25)
            small[k+"-hot"] = large[k+"-hot"] = shared.copy()
            for n in COUNTS:
                for p in (0, 10):
                    a[f"a-{length}-{n}-{t}-{p}"] = shared | dict(
                        cached_tokens=length-16, prime_digest="token", cohort_digests=["contender"],
                        both_active=True, competitor_waiting=True, competitor_first=p == 0,
                        release_ms=27 if p == 0 else 15, queue_ms=12 if p == 0 else 2)

    assert all(row["match"] for row in assess(a, small, large))
    length, n = LENGTHS[0], COUNTS[0]
    k = f"a-{length}-{n}-0-0"
    a[k]["release_ms"] = 27.01
    assert not assess(a, small, large)[0]["match"]
    a[k]["release_ms"] = 27
    a[k]["cohort_digests"] = ["different"]
    assert not assess(a, small, large)[0]["match"]
    a[k]["cohort_digests"] = ["contender"]
    a[k]["prompt"] = [1234, length]
    assert not assess(a, small, large)[0]["match"]
