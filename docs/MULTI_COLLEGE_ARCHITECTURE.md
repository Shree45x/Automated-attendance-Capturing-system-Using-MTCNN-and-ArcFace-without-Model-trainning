# Multi-college architecture

## Current system assessment

The repository has two separate, compatible ways to create embeddings.

| Component | Current responsibility | Current limitation |
| --- | --- | --- |
| `raw_dataset/<student_id>/` | Flat, legacy source images arranged only by student ID. | No college or class context. |
| `face_embd.py` | Walks the flat folders and writes `{student_id: [embedding, ...]}` to `student_embeddings.pkl`. | It has no database or image status tracking. |
| `main.py` | Loads the pickle, captures frames, uses MTCNN, then compares every probe to every stored embedding. | A match is not scoped to a college or class. |
| `demo/pipeline.py` | The most consistent modern pipeline: MTCNN detection, 20% padding, preprocessing, ArcFace embedding, L2 normalisation, and cosine similarity. | Its gallery is only in a browser session. |
| `demo/app.py` | Browser API for temporary enrollment and recognition. | It deliberately writes no persistent enrollment records. |

`demo/pipeline.py` is the source of truth for all future browser enrollment.
Its `extract_faces()` and `embed()` functions already ensure enrollment and
recognition use the same crop, preprocessing, ArcFace model, and
normalisation.  They will be reused rather than copied or rewritten.

## Target hierarchy and storage layout

The relational hierarchy is:

```text
College -> Department -> AcademicYear -> Semester -> Division -> Student
```

Persistent files will use generated IDs/codes, never human-entered names:

```text
data/
  attendance.sqlite3
  colleges/
    COL001/
      AIML/
        2026-27/
          SEM1/
            A/
              students/
                STU000001/
                  profile.json
                  faces/
                    original/
                    approved/
```

The first step creates only `data/colleges/COLnnn/`.  Later services create
the remaining hierarchy after their parent records have been validated.

## Database design

`data/attendance.sqlite3` is the persistent system of record.  Its version-1
schema is already created by this implementation so future steps only need to
add services and routes, not redesign tables.

| Table | Purpose | Key uniqueness rule |
| --- | --- | --- |
| `colleges` | Generated `COLnnn` ID and validated display name. | `college_id`, normalized name. |
| `departments` | College-owned code such as `AIML`. | `(college_pk, department_code)`. |
| `academic_years` | Department-owned label such as `2026-27`. | `(department_pk, academic_year)`. |
| `semesters` | Academic-year-owned semester number. | `(academic_year_pk, semester_number)`. |
| `divisions` | Semester-owned division code such as `A`. | `(semester_pk, division_code)`. |
| `students` | Globally unique generated `STUnnnnnn`, local roll/student number, registration state. | `student_uid`, `(division_pk, student_number)`. |
| `face_images` | SHA-256 de-duplication and outcome for every submitted image. | `(student_pk, content_sha256)`. |
| `embeddings` | One 512-dimensional, L2-normalised ArcFace vector per accepted source image and model. | `(face_image_pk, model_name)`. |

Foreign keys use `ON DELETE RESTRICT`.  This avoids deleting biometric data
or a child class by accident.  The eventual matching query will select only
embeddings whose student belongs to the administrator-selected hierarchy;
that is how embeddings cannot leak across college/class boundaries.

### Registration states

`students.registration_status` will be one of:

```text
PENDING_IMAGES -> ENROLLING -> READY
                         \-> FAILED
PENDING_IMAGES -> CANCELLED
```

The future enrollment service will use a single short SQLite transaction for
each metadata state change.  It saves uploads into a staging directory first,
processes every image independently, and promotes files plus embedding rows
only for accepted images.  A failure leaves a visible `FAILED` state and its
reason rather than an ambiguous, partially enrolled student.

## Image-to-embedding flow (next implementation step)

1. The browser webcam or upload sends a file to the enrollment API.
2. The API hashes it before processing; the `face_images` uniqueness rule
   rejects a duplicate for the same student.
3. `demo.pipeline.decode_data_url()` decodes it and `extract_faces()` runs
   MTCNN plus existing preprocessing.
4. Zero faces and multiple faces are recorded as rejected image outcomes.
5. Exactly one approved crop is saved and passed to `demo.pipeline.embed()`.
6. The returned vector is checked for 512 finite values and L2 normalisation.
7. Only then are the image and embedding rows marked accepted and the student
   is eligible to reach `READY`.
8. Recognition calls the same extraction and embedding functions, then queries
   the selected class scope before applying the existing cosine ranking rule.

The TensorFlow lock already present in `demo/pipeline.py` is retained, so the
MTCNN and ArcFace models are loaded once and inference is serialized safely.

## Migration and backward compatibility

No existing biometric file is changed automatically.

1. Keep `raw_dataset/`, `student_embeddings.pkl`, `face_embd.py`, and
   `main.py` unchanged.  The existing attendance workflow remains runnable.
2. A later explicit migration command will create a chosen `LEGACY` college,
   department, academic year, semester, and division.  It will validate every
   flat folder name, create a student with that value as `student_number`, and
   copy (never move) images into the new directory layout.
3. The migration will re-embed copied source images through
   `demo.pipeline.extract_faces()` plus `embed()` so new records have the same
   enrollment/recognition geometry.  Image-level failures will be reported;
   the old files remain untouched.
4. The legacy pickle will be read only through the existing restricted
   unpickler, validated as 512 finite values, and linked to the migrated
   student when possible.  It is not modified in place.
5. Legacy export remains available.  It will use the new globally unique
   `student_uid` as the pickle key, so the old `main.py` can still read it.
   Scope-aware recognition will live in the new database-backed API.

## Implementation sequence

1. **This step:** SQLite bootstrap, safe storage root, college service, and
   college API with unit/integration tests.
2. Department, academic year, semester, and division services/routes with
   parent-scope checks and directory creation.
3. Student creation, profile JSON, IDs, and transactional enrollment status.
4. Persistent image processing and embedding repository using the existing
   `demo.pipeline` functions.
5. Scoped recognition, legacy migration command, and administrator UI.
