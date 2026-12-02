# Class-wise live attendance

## What is implemented

The attendance system works only after the administrator has selected this
exact chain:

```text
College -> Department -> Academic year -> Semester -> Division -> Start attendance
```

The division is resolved once to an internal database ID.  When a session
starts, the gallery query includes `WHERE students.division_pk = ?`.  It does
not read `student_embeddings.pkl`, the temporary browser demo gallery, or any
other college/class.  This is the boundary that prevents cross-class matches.

Open the operational page at `/attendance`.

## Simple live flow

1. Select every class field and click **Start attendance**.
2. The server requires an active calibration for that division and loads only
   the division's `READY` students with valid 512-value ArcFace vectors.
3. One local webcam thread opens the selected camera index.  It prevents a
   second session from taking the same machine's webcam.
4. For each frame, the existing `demo.pipeline.extract_faces()` performs
   MTCNN detection, 20% padding, lighting correction, eye alignment, and
   histogram equalisation.  Every valid face in the frame is processed, so a
   group can be marked at once.
5. Each face uses the existing `demo.pipeline.embed()` call.  It produces an
   L2-normalised 512-value ArcFace vector.
6. The class gallery is an in-memory `N x 512` NumPy matrix.  One matrix
   multiplication finds cosine scores against all embeddings in the selected
   division.  Scores are reduced to a best score per student, then ranked.
7. A result is accepted only when its score meets the **class-specific
   calibrated threshold** *and* its gap from the runner-up student meets the
   **calibrated minimum margin**.  Otherwise it is `UNKNOWN` or `AMBIGUOUS`.
8. A database uniqueness rule on `(session_id, student_pk)` means one student
   can be marked present only once per session, even when they remain in view.
9. The dashboard shows confidence, similarity, margin, timings, recent
   outcomes, and the current count.  Faculty can save a manual `PRESENT` or
   `ABSENT` correction after the system verifies that student belongs to the
   session's division.
10. Stop the session and download CSV or Excel.  Reports contain every student
    in that division; students without a present record appear as `ABSENT`.

## Modules

| Module | Responsibility |
| --- | --- |
| `management/hierarchy.py` | Validates and resolves the selected college/class chain; creates hierarchy directories. |
| `management/students.py` | Creates globally unique `STU000001` IDs in one division plus `profile.json` and face folders. |
| `management/enrollment.py` | Uses the existing pipeline to accept exactly one face per image, de-duplicates SHA-256 images, validates 512-value embeddings, and changes a student to `READY` after 10 accepted images. |
| `management/calibration.py` | Finds and stores a threshold plus ambiguity margin from separate held-out genuine and impostor samples. |
| `management/attendance.py` | Loads a single class gallery, runs the frame worker, measures timings, writes attendance, applies corrections, and exports rows. |
| `management/attendance_api.py` | Provides start/stop/status/correction/report endpoints. |
| `demo/static/attendance.html` | Provides class selection plus start/stop, live result, correction, CSV, and Excel controls. |

## Timing and retrieval measurements

Every processed frame records these actual `perf_counter()` measurements in
SQLite (`frame_metrics`) and exposes the latest values in the live dashboard:

| Measure | Meaning |
| --- | --- |
| `detection_ms` | MTCNN detection, crop, and preprocessing time for the frame. |
| `embedding_ms` | Sum of ArcFace embedding time for faces found in that frame. |
| `retrieval_ms` | NumPy class-gallery matching time. |
| `total_ms` | End-to-end processing time for that frame. |

MTCNN and ArcFace are warmed in `demo/app.py` and reused through
`demo/pipeline.py`; the worker never reloads either model per frame.

## Calibration is required

There is no fixed `0.45` attendance cutoff.  Before starting a division,
create a calibration profile with `POST /api/admin/calibrations` using
**separate, held-out** observations:

```json
{
  "college_id": "COL001",
  "department_code": "AIML",
  "academic_year": "2026-27",
  "semester_number": 1,
  "division_code": "A",
  "genuine": [{"score": 0.91, "margin": 0.24}],
  "impostor": [{"score": 0.42, "margin": 0.08}]
}
```

At least five samples of each type are required.  A genuine sample is a
held-out photo/frame of its claimed student, scored against an enrollment
gallery that does not contain that same photo.  An impostor sample is an
unknown face, or a face from outside the selected class, scored against the
same class gallery.

The service tries observed score and margin boundaries and selects the rule
with the lowest balanced error.  It stores and displays:

- **FAR** (false acceptance rate): impostor probes incorrectly accepted.
- **FRR** (false rejection rate): genuine probes incorrectly rejected.

Do not treat a small calibration dataset as production accuracy evidence.
Collect classroom-like frames, lighting, distances, masks/glasses, and
look-alike/impostor cases for each class before operational use.

## Liveness boundary

Liveness detection is **not implemented**.  Sessions explicitly store and
return `liveness_status: NOT_IMPLEMENTED`; a recognised printed photo or phone
screen may still be accepted.  Do not claim spoof resistance.

The planned implementation is a separate, testable layer before ArcFace
acceptance:

1. Ask for a randomized head-turn/blink challenge, generated after the camera
opens so it cannot be replayed predictably.
2. Track landmarks across multiple frames and verify the requested temporal
motion (for example eye aspect ratio for blink and yaw change for head turn).
3. Add passive anti-spoof checks only after evaluating them on real print and
screen-replay attacks from the deployment cameras.
4. Store liveness score, decision, false-live rate, and false-reject rate
separately from face-match metrics.
5. Enable attendance acceptance only after that test set meets a documented
operating target; otherwise retain `NOT_IMPLEMENTED` and require faculty
oversight.

## API summary

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/api/admin/departments`, `/academic-years`, `/semesters`, `/divisions` | Create the hierarchy. |
| `POST` | `/api/admin/students` | Create a pending student in one selected division. |
| `POST` | `/api/admin/students/<student_id>/enroll` | Submit 10–15 webcam/upload data URLs for persistent pipeline enrollment. |
| `POST` | `/api/admin/calibrations` | Save a held-out class calibration. |
| `POST` | `/api/attendance/start` | Start the selected class's local webcam session. |
| `POST` | `/api/attendance/sessions/<id>/stop` | Stop it safely. |
| `GET` | `/api/attendance/sessions/<id>` | Status, timing, confidence, margin, and recent results. |
| `POST` | `/api/attendance/sessions/<id>/corrections` | Faculty correction, restricted to the class. |
| `GET` | `/api/attendance/sessions/<id>/report.csv` or `.xlsx` | Attendance report. |

These administration and attendance routes currently have no authentication.
Do not expose them outside a trusted local network until an authenticated,
role-based administrator/faculty layer is added.
