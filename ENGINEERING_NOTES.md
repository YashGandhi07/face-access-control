# Engineering Notes

Longer-form notes on the decisions and bugs behind this project. The README
covers what exists; this is the "why" and "what went wrong," for anyone
(including future me) who wants the reasoning instead of just the result.

## Deciding what not to build

The easiest way to make this project look more finished than it is would
have been to fine-tune the embedding model and quote a confident accuracy
number. Neither happened, on purpose.

The spec's own guidance is: don't fine-tune below ~50 enrolled identities.
The actual enrolled population here is 1-2 people. So the deployed embedder
stays on pretrained ArcFace + multi-shot enrollment (averaging several
embeddings per identity), and `app/embedding/finetune.py` exists only to
prove the fine-tuning *mechanism* works — frozen backbone except the last
block, a real ArcFace-margin loss, a real convergence check — not to
produce a checkpoint the system actually uses. It happily overfits (loss
14.5 -> 0.0) on 6 images, which is exactly what should happen and exactly
why it's not deployed.

Same logic applied to the match threshold: `Settings.match_threshold`
defaults to `-2.0`, a value outside cosine similarity's valid [-1, 1] range.
That's deliberate — an invalid placeholder is harder to mistake for a real,
derived number than a plausible-looking guess like `0.5` would be. The real
threshold gets derived from a FAR=FRR sweep once there's an enrolled
population large enough for that sweep to mean anything.

## Bug #1: a third-party model that silently returns the wrong answer

The liveness model (Silent-Face-Anti-Spoofing / MiniFASNet) is vendored
rather than pip-installed, since it isn't published as a package. While
wiring it up, the obvious thing to do is scale image pixels to `[0, 1]`
before feeding them to the model — that's the standard convention almost
everywhere.

It's also wrong, for this specific model. The upstream `ToTensor`
implementation skips the `/255` normalization step for numpy-array input,
with a comment noting it's for "backward compatibility." The pretrained
weights were trained expecting raw `[0, 255]` float values. Feed it `[0,1]`
data instead and it doesn't crash, doesn't warn — it just confidently
returns the wrong classification every time.

This is the kind of bug that's invisible unless you specifically check
against known-good outputs. It was caught by running the model against the
authors' own sample images (`image_T1.jpg` / `image_F1.jpg`, real and
spoof) before trusting it on anything else, noticing the predictions were
inverted, and tracing it back to the normalization. Now it's a permanent
regression test (`tests/unit/test_liveness.py`) using those same two
images, so it can't silently regress again.

**Takeaway**: "it runs without error" and "it's correct" are different
claims, especially for a pretrained model whose preprocessing conventions
aren't obvious from the code alone. Validate against known ground truth
before trusting a new integration, particularly a security-relevant one.

## Bug #2: three libraries, one OpenMP runtime, one segfault

`torch`, `faiss`, and `onnxruntime` each bundle their own copy of the
OpenMP runtime. Individually, each works fine. Load all three into the
same process — which happens the moment liveness (torch) and matching
(faiss) are both active alongside detection/embedding (onnxruntime) — and
the process aborts or segfaults under load, non-deterministically.

Fixed by setting `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` at the
very top of `app/config.py`, which every entrypoint in the project imports
first (by alphabetical import order — `app.config` sorts before
`app.detection`, `app.embedding`, etc.). Confirmed fixed by running the
full test suite before and after, then confirmed the fix is *import-order
dependent* — not universal — by writing an ad-hoc script that imported the
model modules directly without going through `app.config`, which
reproduced the crash again. That's now a documented gotcha (see Known
Limitations) rather than a fix people can assume applies everywhere.

**Takeaway**: environment-level bugs like this don't show up in unit tests
that mock the heavy dependencies — they only show up when the real
libraries actually load together, which is one reason the project has
integration tests that use real models, not just mocks.

## Deriving a threshold instead of picking one

`app/matching/threshold_sweep.py` sweeps 200 candidate cosine-similarity
thresholds across genuine and unenrolled pairs and reports THREE operating
points, not one, because they trade off differently and picking the wrong
one for the use case is its own kind of guessing:

- **EER** (false accept rate = false reject rate): the standard balanced
  point, correct when both error types cost the same. Wrong assumption for
  access control.
- **Low-FAR** (target ≤0.1%, the spec's own number): stricter, but derived
  from a target percentage that's still somewhat arbitrary.
- **Zero-FAR** (the actual max unenrolled score across every pair measured,
  plus a small margin): the one actually used. For a personal
  access-control system, "never measured to let a stranger in" is a
  stronger and more legible guarantee than a target rate.

Real volunteers declined to be photographed for this project (see README),
so the unenrolled gallery is supplemented with 40 identities from LFW (a
standard public face-verification dataset) — a disclosed workaround, not
the spec's real target population. With 6,111 unenrolled pairs (past the
~1,000+ needed for a meaningful measurement), the zero-FAR threshold
(0.3362) correctly rejected the one then-unenrolled person tested
(`other_person`, score 0.27 against the owner) while every one of the
owner's own photos still cleared it. `other_person` has since been
enrolled as his own real identity (see README) — the live system now
correctly grants him under his own name instead of denying him, which is
the actually-desired outcome; the 40 LFW identities remain the
never-enrolled comparison set for future threshold re-derivation.

Same underlying pattern for `sensitive_action_threshold` (used only for
the owner-recognition welcome flow): its default of 0.4 isn't arbitrary —
it's grounded in actually observed scores (static enrollment photos:
0.65-0.91 genuine; live single-frame webcam grabs during real use:
0.42-0.73 genuine vs 0.31-0.33 for the one unenrolled person tested at
the time).

## Two attacks, one honest negative result

`app/security/adversarial_attack.py` tries to perturb an unauthorized
person's face so its embedding crosses `match_threshold` — i.e. tries to
make `/verify` grant someone it shouldn't. Two different attacks were tried on purpose,
because they make different assumptions about what an attacker has access
to, and the contrast between their results is the actual finding.

**Attack 1 (gradient-based transfer) failed, honestly, at 0%.** The
deployed embedder (buffalo_l/ArcFace) is ONNX-only — there's no way to
compute gradients through it directly. The standard workaround is a
*surrogate*: compute the attack against a different, differentiable model
(here, `facenet_pytorch`'s InceptionResnetV1, already in the repo for the
fine-tuning demo) and hope the perturbation *transfers* to the real target.
It didn't — 0/17 attackers crossed the threshold, and the mean score shift
was slightly *negative*, meaning the surrogate's gradient direction was
actively uninformative about the real model's embedding space, not just
too weak to matter. That's a real result about cross-architecture
transferability, not a failed experiment to bury.

**Attack 2 (black-box query) succeeded at 41%.** Drop the gradients
entirely: just query the real deployed model's own returned score and keep
whichever random pixel-block tweak improves it (greedy hill-climbing, no
architecture knowledge needed at all). 7 of 17 attackers crossed the
threshold, one in as few as 62 queries. The lesson: an attack that only
needs the target's own output — which `/verify`'s response provides
directly — doesn't care what's running underneath, so "we use a different
model than the surrogate" is not a defense against it.

**The mitigation that actually matters here was already deployed, for a
different reason.** JPEG re-compression (a common image-level defense)
only dropped the success rate from 41.2% to 35.3% — a partial, honestly
reported effect, not a fix. But `Settings.verify_rate_limit`
(10 requests/minute, added earlier for unrelated abuse-prevention reasons)
means the 800-query attack that took 27 seconds unrestricted would take 80
minutes against the real API. The strongest defense against this specific
attack class turned out to be a rate limit that was already there, because
the attack's core weakness — needing hundreds of real queries — is exactly
what a rate limit taxes.

## What's still open

- The match threshold is now real (see above), derived from exactly the
  population this project targets: 2 real enrolled identities, everyone
  else denied by default. That's a deliberate scope decision, not a gap to
  close by chasing the spec's aspirational 50-500 person population.
- `/verify` now gates on liveness and mask (a failed check denies access
  regardless of match score), using each model's own decision as a
  conservative default rather than a threshold tuned against measured
  presentation-attack data on this camera. This is a deliberate tradeoff:
  accept more false rejections now in exchange for never silently granting
  a known-suspicious case.

See `README.md` → Known Limitations for the full, current list.
