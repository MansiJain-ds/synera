"""
core/models.py
The UNIFIED data layer. Every silo (rider app, picking, orders/customers, inventory, machines,
payments) writes into ONE `events` table, plus entity tables for the things events talk about.

SQLite by default (zero setup on a laptop). Set SYNERA_DB_URL to a PostgreSQL URL to switch,
e.g.  postgresql+psycopg2://user:pass@host/synera   (nothing else in the code changes).
The legacy demo tables (database.py) are untouched and live in a different database file.
"""
import os
from datetime import datetime

from sqlalchemy import (JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

_default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "synera_unified.db")
DB_URL = os.getenv("SYNERA_DB_URL", "sqlite:///" + _default)

# the six data sources (silos) and the event types each one may send
SOURCES = {
    "rider":     {"assigned", "picked_up", "location_ping", "delivered", "idle", "cancelled"},
    "picking":   {"pick_started", "pick_finished", "item_not_found", "substitution", "pack_time"},
    "order":     {"placed", "cancelled", "complaint", "refund"},
    "inventory": {"stock_count", "expiry", "stock_out", "mismatch"},
    "machine":   {"temperature", "power", "door", "compressor", "device_offline", "device_online"},
    "payment":   {"success", "failure", "gateway_latency"},
}
ENTITY_FOR_SOURCE = {"rider": "rider", "picking": "picker", "order": "order",
                     "inventory": "sku", "machine": "machine", "payment": "order"}


class Base(DeclarativeBase):
    pass


class Store(Base):
    __tablename__ = "stores"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    city: Mapped[str] = mapped_column(String(60), index=True)
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    capacity_orders_per_hour: Mapped[int] = mapped_column(Integer, default=120)


class Product(Base):
    __tablename__ = "products"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    category: Mapped[str] = mapped_column(String(60), index=True)
    price_inr: Mapped[float] = mapped_column(Float)
    shelf_life_days: Mapped[int | None] = mapped_column(Integer)
    needs_cold_chain: Mapped[int] = mapped_column(Integer, default=0)


class Inventory(Base):
    __tablename__ = "inventory"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    stock_qty: Mapped[int] = mapped_column(Integer, default=0)
    is_visible: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index("ix_inv_store_product", "store_id", "product_id", unique=True),)


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    city: Mapped[str | None] = mapped_column(String(60))
    language: Mapped[str | None] = mapped_column(String(20))   # en / hi / hinglish
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Rider(Base):
    __tablename__ = "riders"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    name: Mapped[str | None] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), default="idle")   # idle / assigned / delivering / offline
    last_seen: Mapped[datetime | None] = mapped_column(DateTime)


class Picker(Base):
    __tablename__ = "pickers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    name: Mapped[str | None] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), default="idle")


class Machine(Base):
    __tablename__ = "machines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    kind: Mapped[str] = mapped_column(String(30))              # freezer / scanner / printer / ups
    label: Mapped[str | None] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), default="online")   # online / offline
    last_value: Mapped[float | None] = mapped_column(Float)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime)


class Order(Base):
    __tablename__ = "orders"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    customer_id: Mapped[int | None] = mapped_column(ForeignKey("customers.id"), index=True)
    rider_id: Mapped[int | None] = mapped_column(ForeignKey("riders.id"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="placed", index=True)
    total_inr: Mapped[float] = mapped_column(Float, default=0)
    placed_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime)
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    qty: Mapped[int] = mapped_column(Integer, default=1)
    price_inr: Mapped[float] = mapped_column(Float)
    order: Mapped[Order] = relationship(back_populates="items")


class Complaint(Base):
    __tablename__ = "complaints"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    order_id: Mapped[int | None] = mapped_column(ForeignKey("orders.id"))
    text: Mapped[str] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(20))
    category: Mapped[str | None] = mapped_column(String(40), index=True)   # set by the NLP classifier (phase C)
    confidence: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    issue_type: Mapped[str] = mapped_column(String(40))
    external_number: Mapped[str | None] = mapped_column(String(40))   # ServiceNow INC number
    source: Mapped[str] = mapped_column(String(20), default="mock")   # servicenow / mock
    status: Mapped[str] = mapped_column(String(20), default="Open")
    evidence: Mapped[str | None] = mapped_column(Text)
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime)


class Action(Base):
    """An action SYNERA took or proposed (phase D): playbook, mode AUTO / NEEDS_APPROVAL, state, rollback info."""
    __tablename__ = "actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), index=True)
    playbook: Mapped[str] = mapped_column(String(60))
    mode: Mapped[str] = mapped_column(String(20))
    state: Mapped[str] = mapped_column(String(20), default="proposed")  # proposed / approved / executed / rolled_back / rejected
    confidence: Mapped[float | None] = mapped_column(Float)
    payload: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int | None] = mapped_column(Integer, index=True)
    actor: Mapped[str] = mapped_column(String(60))      # 'synera-ai', 'api:rider', 'user:manager' ...
    what: Mapped[str] = mapped_column(String(200))
    why: Mapped[str | None] = mapped_column(Text)
    at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Event(Base):
    """THE unified event stream. Every signal from every silo is one row here."""
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[int] = mapped_column(Integer)
    ts: Mapped[datetime] = mapped_column(DateTime)
    source: Mapped[str] = mapped_column(String(20))         # rider / picking / order / inventory / machine / payment
    entity_type: Mapped[str] = mapped_column(String(20))    # rider / picker / order / sku / machine
    entity_id: Mapped[str | None] = mapped_column(String(40))
    event_type: Mapped[str] = mapped_column(String(30))
    value: Mapped[float | None] = mapped_column(Float)
    meta: Mapped[dict | None] = mapped_column("metadata", JSON)
    __table_args__ = (Index("ix_events_store_ts", "store_id", "ts"),
                      Index("ix_events_store_src_type_ts", "store_id", "source", "event_type", "ts"))


engine = create_engine(DB_URL, future=True, connect_args={"check_same_thread": False, "timeout": 30}
                       if DB_URL.startswith("sqlite") else {})
if DB_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.close()

Session = sessionmaker(bind=engine, expire_on_commit=False, future=True)


def init_db():
    Base.metadata.create_all(engine)


_ready = False


def ensure_db():
    """Create the tables once per process (cheap and safe to call from anywhere)."""
    global _ready
    if not _ready:
        init_db()
        _ready = True
