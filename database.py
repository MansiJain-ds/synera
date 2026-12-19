"""
database.py
All SQLite code lives in this one file.

Thread safety (why "database is locked" cannot happen here):
  * Flask threads and the APScheduler thread share this file, so EVERY function opens its own
    short-lived connection with check_same_thread=False and closes it again.
  * All writes go through one lock (write_lock), so only one thread writes at a time.
  * WAL mode lets readers keep reading while a write happens, and busy_timeout makes a
    connection wait up to 30 seconds instead of failing immediately.
  * The browser never opens the database. It talks to the Flask backend over HTTP.
"""
import os
import random
import sqlite3
import threading
from datetime import datetime, timedelta

# the database file sits next to this script (tests can override it with SYNERA_DB)
DB_PATH = os.getenv("SYNERA_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "synera.db"))
write_lock = threading.RLock()

FREEZER_LIMIT = -10.0     # above this temperature frozen food is unsafe (deg C)


def get_connection():
    """Open a new connection. check_same_thread=False lets other threads use it."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row            # rows behave like dictionaries
    conn.execute("PRAGMA busy_timeout=30000")  # wait up to 30 s if another thread is writing
    return conn


def query(sql, params=()):
    """Run a SELECT and return a list of dictionaries."""
    conn = get_connection()
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def execute(sql, params=()):
    """Run one INSERT / UPDATE / DELETE. Returns the id of the new row."""
    with write_lock:
        conn = get_connection()
        try:
            cursor = conn.execute(sql, params)
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()


def execute_many(sql, rows):
    """Run the same INSERT for many rows in ONE transaction (fast and all-or-nothing)."""
    with write_lock:
        conn = get_connection()
        try:
            conn.executemany(sql, rows)
            conn.commit()
        finally:
            conn.close()


def now_str():
    """Timestamps keep microseconds, so two events in the same second are still in the right order."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def minutes_ago_str(minutes):
    return (datetime.now() - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S.%f")


# ---------------------------------------------------------------- tables
def create_tables():
    sql = """
    CREATE TABLE IF NOT EXISTS stores (
        store_id      INTEGER PRIMARY KEY,
        name          TEXT NOT NULL,
        city          TEXT,
        freezer_state TEXT DEFAULT 'normal'      -- 'normal' or 'failed'
    );
    CREATE TABLE IF NOT EXISTS freezer_logs (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        store_id    INTEGER NOT NULL REFERENCES stores(store_id),
        temperature REAL NOT NULL,
        logged_at   TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS complaints (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        store_id    INTEGER NOT NULL REFERENCES stores(store_id),
        text        TEXT NOT NULL,
        category    TEXT,                         -- decided by the AI
        confidence  REAL,                         -- AI confidence 0 to 1
        root_cause  TEXT,
        created_at  TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS tickets (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        store_id    INTEGER NOT NULL REFERENCES stores(store_id),
        issue_type  TEXT,                         -- 'freezer_failure' or 'delivery_delay'
        sn_number   TEXT,                         -- e.g. INC0010023
        sn_sys_id   TEXT,                         -- ServiceNow internal id (needed to update it)
        source      TEXT,                         -- 'servicenow' or 'mock'
        sn_sync     TEXT DEFAULT 'n/a',           -- 'n/a' (mock), 'ok', 'pending' (retry later) or 'failed'
        priority    TEXT,
        summary     TEXT,
        status      TEXT DEFAULT 'Open',          -- 'Open' or 'Resolved'
        opened_at   TEXT,
        closed_at   TEXT,
        evidence    TEXT,                         -- what the AI saw, e.g. "3 spoilage complaints + freezer at -3.6 C"
        root_cause  TEXT,                         -- what the AI concluded
        hidden_count INTEGER DEFAULT 0            -- how many products were hidden by this ticket
    );
    CREATE TABLE IF NOT EXISTS inventory (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        store_id     INTEGER NOT NULL REFERENCES stores(store_id),
        product_name TEXT NOT NULL,
        category     TEXT NOT NULL,               -- 'frozen', 'dairy', 'bakery' or 'beverages'
        price        INTEGER,
        stock_qty    INTEGER,
        is_visible   INTEGER DEFAULT 1,           -- 1 = shown in the app, 0 = hidden
        icon         TEXT
    );
    CREATE TABLE IF NOT EXISTS activity (         -- the "what SYNERA did" timeline shown on the dashboard
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        store_id   INTEGER,
        kind       TEXT,                          -- complaint, sensor, rule, hide, ticket, recover, info
        message    TEXT,
        created_at TEXT
    );
    """
    with write_lock:
        conn = get_connection()
        try:
            conn.execute("PRAGMA journal_mode=WAL")        # set once; it is stored inside the database file
            conn.executescript(sql)
            # An older synera.db (from the first version) may miss the new ticket columns: add them.
            columns = [row["name"] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()]
            for name, definition in (("issue_type", "TEXT"), ("sn_sync", "TEXT DEFAULT 'n/a'"), ("evidence", "TEXT"),
                                     ("root_cause", "TEXT"), ("hidden_count", "INTEGER DEFAULT 0")):
                if name not in columns:
                    conn.execute("ALTER TABLE tickets ADD COLUMN %s %s" % (name, definition))
            if "icon" not in [row["name"] for row in conn.execute("PRAGMA table_info(inventory)").fetchall()]:
                conn.execute("ALTER TABLE inventory ADD COLUMN icon TEXT")
            # Safety net against duplicate tickets: the database itself refuses a second OPEN ticket
            # for the same store and issue type, even if two threads try at the same moment.
            try:
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_open_ticket ON tickets(store_id, issue_type) "
                             "WHERE status='Open'")
            except sqlite3.IntegrityError:
                print("[DB] Old duplicate open tickets found; click 'Reset Demo State' to clean up.")
            conn.commit()
        finally:
            conn.close()


STORES = [  # store_id, area, city
    (101, "Indrapuri", "Bhopal"), (102, "MP Nagar", "Bhopal"), (103, "Vijay Nagar", "Indore"),
    (104, "Koramangala", "Bengaluru"), (105, "Andheri West", "Mumbai"), (106, "Saket", "Delhi"),
]
CATALOG = {  # category: [(product name, price in rupees, icon)]
    "frozen": [("Vanilla Ice Cream", 120, "🍨"), ("Kulfi", 60, "🍦"), ("Frozen Momos", 140, "🥟"), ("Frozen Sweet Corn", 85, "🌽")],
    "dairy": [("Amul Milk", 32, "🥛"), ("Fresh Curd", 45, "🥣"), ("Paneer", 90, "🧀")],
    "bakery": [("Bread", 40, "🍞"), ("Croissant", 60, "🥐"), ("Garlic Bread", 70, "🥖")],
    "beverages": [("Cold Coffee", 85, "🥤"), ("Orange Juice", 70, "🍊"), ("Mineral Water", 20, "💧"), ("Coconut Water", 55, "🥥")],
}
CATEGORIES = list(CATALOG)


def _items_for_store(store_id):
    """Every store has all 4 frozen items plus 4 to 6 others, so 8 to 10 products in total."""
    rnd = random.Random(store_id)                      # same store always gets the same shelf
    items = [(name, "frozen", price, icon) for name, price, icon in CATALOG["frozen"]]
    rest = []
    for category in ("dairy", "bakery", "beverages"):
        choice = rnd.choice(CATALOG[category])
        items.append((choice[0], category, choice[1], choice[2]))
        rest += [(n, category, p, i) for n, p, i in CATALOG[category] if n != choice[0]]
    return items + rnd.sample(rest, rnd.randint(1, 3))


def _history_rows(store_id):
    """40 normal readings, one every 30 seconds, so the chart is not empty at start."""
    rows = []
    for i in range(40, 0, -1):
        when = (datetime.now() - timedelta(seconds=30 * i)).strftime("%Y-%m-%d %H:%M:%S.%f")
        rows.append((store_id, round(random.uniform(-20, -18), 1), when))
    return rows


def _fill_inventory(store_id):
    execute_many("INSERT INTO inventory (store_id, product_name, category, price, stock_qty, icon) VALUES (?, ?, ?, ?, ?, ?)",
                 [(store_id, n, c, p, random.randint(15, 60), icon) for n, c, p, icon in _items_for_store(store_id)])


def seed_data():
    """Make sure all 6 dark stores exist with their inventory and some normal freezer history.
    (Also upgrades a database that was created by the older 3-store version.)"""
    have = {row["store_id"] for row in query("SELECT store_id FROM stores")}
    for store_id, name, city in STORES:
        if store_id not in have:
            execute("INSERT INTO stores (store_id, name, city) VALUES (?, ?, ?)", (store_id, name, city))
            execute_many("INSERT INTO freezer_logs (store_id, temperature, logged_at) VALUES (?, ?, ?)", _history_rows(store_id))
    outdated = query("SELECT COUNT(*) AS n FROM inventory WHERE icon IS NULL OR category NOT IN ('frozen','dairy','bakery','beverages')")[0]["n"]
    stocked = {row["store_id"] for row in query("SELECT DISTINCT store_id FROM inventory")}
    if outdated or len(stocked) < len(STORES):
        execute("DELETE FROM inventory")
        for store_id, _, _ in STORES:
            _fill_inventory(store_id)


def reset_demo_data():
    """Back to a clean start: no complaints, no tickets, every freezer at -18, every product visible."""
    with write_lock:
        conn = get_connection()
        try:
            conn.execute("DELETE FROM complaints")
            conn.execute("DELETE FROM tickets")
            conn.execute("DELETE FROM activity")
            conn.execute("DELETE FROM freezer_logs")
            conn.execute("UPDATE stores SET freezer_state='normal'")
            conn.execute("UPDATE inventory SET is_visible=1")
            for store_id, _, _ in STORES:
                conn.executemany("INSERT INTO freezer_logs (store_id, temperature, logged_at) VALUES (?, ?, ?)", _history_rows(store_id))
                conn.execute("INSERT INTO freezer_logs (store_id, temperature, logged_at) VALUES (?, -18.0, ?)", (store_id, now_str()))
            conn.commit()
        finally:
            conn.close()


# ---------------------------------------------------------------- small helpers used by backend.py
def add_freezer_log(store_id, temperature):
    execute("INSERT INTO freezer_logs (store_id, temperature, logged_at) VALUES (?, ?, ?)",
            (store_id, temperature, now_str()))


def latest_temp(store_id):
    rows = query("SELECT temperature FROM freezer_logs WHERE store_id=? ORDER BY id DESC LIMIT 1", (store_id,))
    return rows[0]["temperature"] if rows else None


def add_complaint(store_id, text, category, confidence, root_cause):
    return execute("INSERT INTO complaints (store_id, text, category, confidence, root_cause, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?)", (store_id, text, category, confidence, root_cause, now_str()))


def last_closed_at(store_id, issue_type):
    rows = query("SELECT MAX(closed_at) AS t FROM tickets WHERE store_id=? AND issue_type=? AND status='Resolved'",
                 (store_id, issue_type))
    return rows[0]["t"]


def count_new_complaints(store_id, category, minutes=30, issue_type=None):
    """Complaints of one category in the last N minutes.
    Complaints from before the last resolved ticket do not count again, so a fixed problem cannot re-trigger itself."""
    since = minutes_ago_str(minutes)
    closed = last_closed_at(store_id, issue_type) if issue_type else None
    if closed and closed > since:
        since = closed
    rows = query("SELECT COUNT(*) AS n FROM complaints WHERE store_id=? AND category=? AND created_at>?",
                 (store_id, category, since))
    return rows[0]["n"]


def count_recent_complaints(store_id, category, minutes=30):
    return count_new_complaints(store_id, category, minutes)


# ---- tickets
def claim_ticket(store_id, issue_type, summary, priority, evidence="", root_cause=""):
    """Step 1 of creating a ticket: reserve the row. Returns its id, or None if an open ticket
    for this store and issue already exists (the unique index refuses the second one)."""
    try:
        return execute("INSERT INTO tickets (store_id, issue_type, summary, priority, status, opened_at, source, sn_sync, evidence, root_cause) "
                       "VALUES (?, ?, ?, ?, 'Open', ?, 'pending', 'n/a', ?, ?)",
                       (store_id, issue_type, summary, priority, now_str(), evidence, root_cause))
    except sqlite3.IntegrityError:
        return None


def set_ticket_hidden_count(ticket_id, count):
    execute("UPDATE tickets SET hidden_count=? WHERE id=?", (count, ticket_id))


def latest_ticket(store_id, issue_type):
    rows = query("SELECT * FROM tickets WHERE store_id=? AND issue_type=? ORDER BY id DESC LIMIT 1", (store_id, issue_type))
    return rows[0] if rows else None


def count_sensor_logs(store_id, minutes=10):
    return query("SELECT COUNT(*) AS n FROM freezer_logs WHERE store_id=? AND logged_at>?", (store_id, minutes_ago_str(minutes)))[0]["n"]


# ---- the activity timeline
def log_activity(store_id, kind, message):
    execute("INSERT INTO activity (store_id, kind, message, created_at) VALUES (?, ?, ?, ?)", (store_id, kind, message, now_str()))


def recent_activity(limit=30):
    return query("SELECT * FROM activity ORDER BY id DESC LIMIT ?", (limit,))


def finish_ticket(ticket_id, number, sys_id, source):
    """Step 2: save the ServiceNow (or mock) number into the reserved row."""
    execute("UPDATE tickets SET sn_number=?, sn_sys_id=?, source=? WHERE id=?", (number, sys_id, source, ticket_id))


def get_open_ticket(store_id, issue_type=None):
    if issue_type:
        rows = query("SELECT * FROM tickets WHERE store_id=? AND issue_type=? AND status='Open' ORDER BY id DESC LIMIT 1",
                     (store_id, issue_type))
    else:
        rows = query("SELECT * FROM tickets WHERE store_id=? AND status='Open' ORDER BY id DESC LIMIT 1", (store_id,))
    return rows[0] if rows else None


def get_open_tickets(store_id=None, issue_type=None):
    sql, params = "SELECT * FROM tickets WHERE status='Open'", []
    if store_id is not None:
        sql += " AND store_id=?"
        params.append(store_id)
    if issue_type:
        sql += " AND issue_type=?"
        params.append(issue_type)
    return query(sql + " ORDER BY id", tuple(params))


def close_ticket(ticket_id, sn_sync):
    execute("UPDATE tickets SET status='Resolved', closed_at=?, sn_sync=? WHERE id=?", (now_str(), sn_sync, ticket_id))


def tickets_waiting_for_sync():
    return query("SELECT * FROM tickets WHERE status='Resolved' AND sn_sync='pending' AND sn_sys_id IS NOT NULL")


def set_sync(ticket_id, sn_sync):
    execute("UPDATE tickets SET sn_sync=? WHERE id=?", (sn_sync, ticket_id))


# ---- inventory / stores
def set_frozen_visibility(store_id, visible):
    execute("UPDATE inventory SET is_visible=? WHERE store_id=? AND category='frozen'", (1 if visible else 0, store_id))


def set_freezer_state(store_id, state):
    execute("UPDATE stores SET freezer_state=? WHERE store_id=?", (state, store_id))
