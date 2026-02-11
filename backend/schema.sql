
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS responses(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  type TEXT CHECK(type IN ('hr','tech')) NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  feedback TEXT NOT NULL,
  score REAL NOT NULL
);
