# Secure multi-college deployment

## Relationships and isolation

```text
College 1---* Department 1---* AcademicYear 1---* Semester 1---* Division
                                                               |
                                                               *--- Student
                                                                     |
                                                                     *--- FaceImage 1---1 Embedding

User --(college scope)--> College
Faculty --(faculty_divisions)--> Division
AttendanceSession --> Division
AttendanceRecord -- unique(session_id, student_pk) --> Student
```

An embedding is selected only through `students.division_pk`. The attendance
engine receives a server-resolved `ClassScope`, not a client assertion that a
student belongs to a class. The query that loads vectors includes the exact
selected division and `registration_status = 'READY'`.

## Roles and checks

| Role | Allowed scope |
| --- | --- |
| Super Admin | All colleges, accounts, and configuration. |
| College Admin | Management and attendance inside their single database-assigned college. |
| Faculty | Attendance start/stop/correction only for explicitly assigned divisions. |
| Viewer | Read-only attendance session/report data in their college. |

Every protected request first obtains the server-side principal from an opaque
session token. The server then resolves the requested college or division from
SQLite and compares its real `college_pk`/`division_pk` with that principal.
It does not trust a `college_id`, `division_code`, student ID, or session ID
sent by the browser.

## Authentication and session security

- Passwords use Werkzeug `scrypt` hashes; plaintext passwords are never stored.
- The browser receives an opaque random session token in a signed, HttpOnly,
  SameSite=Lax Flask cookie. SQLite stores only its SHA-256 hash.
- Logout revokes the server-side session. Password-version checking invalidates
  old sessions after a password rotation is added.
- Every unsafe request needs a per-session `X-CSRF-Token`; fetch it from
  `GET /api/auth/csrf` before login or other POST/PUT/DELETE requests.
- Set `RAR_SECRET_KEY` to a long random value in production. Set
  `RAR_COOKIE_SECURE=1` behind HTTPS. Never put either in source control.
- Bootstrap the first account once with `RAR_BOOTSTRAP_TOKEN`; after the first
  user exists, bootstrap is permanently disabled.

## Secure setup

Set deployment secrets outside Git, then start the application:

```powershell
$env:RAR_SECRET_KEY = "generate-a-long-random-secret-in-a-secret-manager"
$env:RAR_BOOTSTRAP_TOKEN = "one-time-bootstrap-token"
$env:RAR_COOKIE_SECURE = "1"  # HTTPS deployment only
```

1. Call `GET /api/auth/csrf` and retain the returned token/cookie.
2. Call `POST /api/auth/bootstrap` once, with the CSRF header, bootstrap token,
   username, and a 12+ character password.
3. Log in through `POST /api/auth/login`; use its rotated CSRF token for later
   unsafe requests.
4. A Super Admin creates a College Admin scoped to a college. That admin creates
   Faculty/Viewer users only for the same college. Assign Faculty to divisions.

The current browser demo has no sign-in screen; use these APIs or add a
separate authenticated UI before internet exposure.

## Upload and biometric controls

- Enrollment accepts only `data:image/jpeg` and `data:image/png` payloads,
  16 MB or smaller per image, and at most 30 per request.
- The existing OpenCV/MTCNN decode is still the final content validation.
- The SHA-256 uniqueness rule prevents the same student image from being
  processed repeatedly.
- Validated IDs, containment checks, and resolved paths prevent traversal.
- Face directories, `data/`, `.deepface/`, pickles, and logs are Git-ignored.
- Raw embedding export endpoints now return HTTP 410. Embeddings never appear
  in attendance, reports, audit logs, or public APIs.

Use OS volume encryption, restrictive directory ACLs for the account running
Flask, and a managed database-encryption solution (such as SQLCipher) before
placing real biometric data on a production host. Plain SQLite does not encrypt
data at rest by itself.

## Audit and attendance integrity

`audit_logs` records actor, action, target, college scope, timestamp, source
IP, and privacy-safe details. It intentionally excludes passwords, session
tokens, face images, and embeddings. Current audited actions include login,
logout, account creation, hierarchy/student/enrollment changes, calibration,
attendance start/stop, and faculty corrections.

Attendance records use a database transaction and
`UNIQUE(session_id, student_pk)`. Recognition can therefore see a student in
many frames but cannot create duplicate presence rows. Manual corrections are
restricted to a student whose division is the session's division and are
audited with their reason.

## Backup and recovery

`management.backup.BackupService.create()` uses SQLite's online backup API,
runs `PRAGMA integrity_check`, and writes into `data/backups/`, outside static
content. Backups contain biometric data, so encrypt them with your backup
system, restrict ACLs, and keep them out of Git.

Recovery is intentionally **not** an HTTP endpoint. Stop the app, verify the
backup with `BackupService.verify()`, make a current safety copy, then run
`restore_in_maintenance_mode()` through an approved maintenance procedure.
Start the app and run tests/health checks before reopening access.

## Retention and deletion policy

Adopt a written policy before collecting biometric data:

1. Keep raw images only for the minimum enrollment/appeal period.
2. Retain embeddings and attendance only for the documented academic/legal
   period and only with valid consent.
3. On withdrawal, graduation, or a verified deletion request, revoke access,
   purge face files and embeddings from the live database, record an audit
   event, and let encrypted backup retention expire on schedule.
4. Do not silently delete attendance records required by policy; anonymize or
   retain only where the applicable institution policy and law require it.

Deletion from a live SQLite database does not erase historic encrypted backups;
that is why backup retention must be short, documented, and enforced.
