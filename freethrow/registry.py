"""Versioned SQLite registry. Video and immutable run artifacts stay in file storage."""

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROLES = ("researcher", "annotator", "reviewer", "coach")
CODE = r"[A-Za-z0-9_-]{1,48}"
SCHEMA = """
CREATE TABLE users(code TEXT PRIMARY KEY, role TEXT NOT NULL, salt BLOB NOT NULL, digest BLOB NOT NULL);
CREATE TABLE sessions(token TEXT PRIMARY KEY, user TEXT NOT NULL REFERENCES users, expires INTEGER NOT NULL);
CREATE TABLE studies(code TEXT PRIMARY KEY);
CREATE TABLE protocols(id INTEGER PRIMARY KEY, study TEXT NOT NULL REFERENCES studies, version INTEGER NOT NULL, rules TEXT NOT NULL, locked INTEGER NOT NULL DEFAULT 0, UNIQUE(study,version));
CREATE TABLE participants(code TEXT PRIMARY KEY, hand TEXT NOT NULL, cohort TEXT NOT NULL);
CREATE TABLE consents(id INTEGER PRIMARY KEY, participant TEXT NOT NULL REFERENCES participants, status TEXT NOT NULL, recorded TEXT NOT NULL, actor TEXT NOT NULL REFERENCES users);
CREATE TABLE trials(code TEXT PRIMARY KEY, participant TEXT NOT NULL REFERENCES participants, protocol INTEGER NOT NULL REFERENCES protocols, outcome TEXT NOT NULL, coach TEXT REFERENCES users);
CREATE TABLE videos(id TEXT PRIMARY KEY, trial TEXT NOT NULL REFERENCES trials, source_hash TEXT NOT NULL, view TEXT NOT NULL, fps REAL NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, UNIQUE(trial,view));
CREATE TABLE runs(id TEXT PRIMARY KEY, video TEXT NOT NULL REFERENCES videos, retry_of TEXT REFERENCES runs);
CREATE TABLE artifacts(id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs, kind TEXT NOT NULL, actor TEXT REFERENCES users, reference TEXT REFERENCES artifacts, note TEXT NOT NULL DEFAULT '');
CREATE TABLE audit(id INTEGER PRIMARY KEY, stamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, actor TEXT, action TEXT NOT NULL, target TEXT NOT NULL);
CREATE INDEX consent_participant ON consents(participant,id);
CREATE INDEX artifact_run ON artifacts(run);
PRAGMA user_version=2;
"""


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600000)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Registry:
    def __init__(self, root: Path):
        self.path = root.with_name(root.name + ".sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection(True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement)
            elif version == 1:  # SDD 2.1: a retry is a new run that names the one it repeats
                db.execute("ALTER TABLE runs ADD COLUMN retry_of TEXT REFERENCES runs")
                db.execute("PRAGMA user_version=2")
            elif version != 2:
                raise ValueError(
                    "Unsupported registry schema; use the matching application version"
                )
        self.path.chmod(0o600)

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db
        finally:
            db.close()

    def add_user(self, code, role, password):
        if (
            not re.fullmatch(CODE, code)
            or role not in ROLES
            or not 12 <= len(password) <= 256
        ):
            raise ValueError(
                "Use a coded username, supported role and 12–256 character password"
            )
        salt = secrets.token_bytes(16)
        with self.connection(True) as db:
            db.execute(
                "INSERT INTO users VALUES(?,?,?,?)",
                (code, role, salt, password_hash(password, salt)),
            )
            self.audit(db, code, "workstation account created", role)

    def login(self, code, password):
        with self.connection() as db:
            user = db.execute("SELECT * FROM users WHERE code=?", (code,)).fetchone()
        digest = password_hash(password, user["salt"] if user else bytes(16))
        if not user or not hmac.compare_digest(digest, user["digest"]):
            return None
        token = secrets.token_urlsafe(32)
        with self.connection(True) as db:
            db.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
            db.execute(
                "INSERT INTO sessions VALUES(?,?,?)",
                (token_hash(token), code, int(time.time()) + 8 * 3600),
            )
            self.audit(db, code, "login", "")
        return token

    def identity(self, token):
        with self.connection() as db:
            return db.execute(
                "SELECT code,role FROM sessions JOIN users ON users.code=sessions.user WHERE token=? AND expires>?",
                (token_hash(token), time.time()),
            ).fetchone()

    @staticmethod
    def audit(db, actor, action, target):
        db.execute(
            "INSERT INTO audit(actor,action,target) VALUES(?,?,?)",
            (actor, action, target),
        )

    @staticmethod
    def trial(db, code):
        return db.execute(
            """SELECT t.*,p.hand,p.cohort,c.study,c.rules,c.version,
            (SELECT status FROM consents WHERE participant=p.code ORDER BY id DESC LIMIT 1) AS consent
            FROM trials t JOIN participants p ON p.code=t.participant
            JOIN protocols c ON c.id=t.protocol WHERE t.code=?""",
            (code,),
        ).fetchone()

    def access(self, job):
        with self.connection() as db:
            row = db.execute(
                "SELECT trial FROM runs JOIN videos ON video=videos.id WHERE runs.id=?",
                (job,),
            ).fetchone()
            return self.trial(db, row[0]) if row else None

    def artifact(self, job, key, kind, actor, reference=None, note=""):
        with self.connection(True) as db:
            if db.execute("SELECT 1 FROM runs WHERE id=?", (job,)).fetchone():
                db.execute(
                    "INSERT INTO artifacts VALUES(?,?,?,?,?,?)",
                    (key, job, kind, actor, reference, note),
                )
            self.audit(db, actor, kind, key)
