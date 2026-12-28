from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from service.config import DATABASE_URL


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    # create_all does not change existing tables, so add any missing columns.
    existing = {column["name"] for column in inspect(engine).get_columns("jobs")}
    with engine.begin() as connection:
        if "attempts" not in existing:
            connection.execute(text("ALTER TABLE jobs ADD COLUMN attempts INTEGER DEFAULT 0 NOT NULL"))
        if "error" not in existing:
            connection.execute(text("ALTER TABLE jobs ADD COLUMN error TEXT"))
