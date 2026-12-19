#!/usr/bin/env python3
"""
TNGTrading — Part IV SQLAlchemy ORM Models & Engine
Maps all 7 PostgreSQL tables from sql/01_logical_schema.sql with explicit
relationships, constraints, and connection pooling (ORM extra-credit module).
"""

import os
from datetime import datetime
from decimal import Decimal
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    CHAR,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


def get_database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL not set in .env or environment.")
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


engine = create_engine(
    get_database_url(),
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class GalaxyClass(Base):
    __tablename__ = "galaxy_class"

    class_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    class_name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    available_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    scarcity_multiplier: Mapped[Decimal] = mapped_column(Numeric(5, 3), nullable=False, default=Decimal("1.000"))
    last_computed: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())

    galaxies: Mapped[list["Galaxy"]] = relationship(back_populates="galaxy_class")


class Galaxy(Base):
    __tablename__ = "galaxy"

    galaxy_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    class_id: Mapped[int] = mapped_column(ForeignKey("galaxy_class.class_id", ondelete="RESTRICT"), nullable=False, default=0)
    stellar_mass_msun: Mapped[float] = mapped_column(Float, nullable=False)
    gas_metallicity: Mapped[float] = mapped_column(Float, nullable=False)
    half_mass_radius_kpc: Mapped[float] = mapped_column(Float, nullable=False)
    ssfr_per_yr: Mapped[float] = mapped_column(Float, nullable=False)
    class_confidence: Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 4))
    ml_model_version: Mapped[Optional[str]] = mapped_column(String(64))
    is_sold: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    galaxy_class: Mapped["GalaxyClass"] = relationship(back_populates="galaxies")
    assets: Mapped[list["Asset"]] = relationship(back_populates="galaxy", cascade="all, delete-orphan")
    valuations: Mapped[list["Valuation"]] = relationship(
        back_populates="galaxy",
        order_by="desc(Valuation.calculated_at)",
        cascade="all, delete-orphan",
    )
    order_item: Mapped[Optional["OrderItem"]] = relationship(back_populates="galaxy", uselist=False)


class Asset(Base):
    __tablename__ = "asset"

    asset_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    galaxy_id: Mapped[int] = mapped_column(ForeignKey("galaxy.galaxy_id", ondelete="CASCADE"), nullable=False)
    storage_uri: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    file_format: Mapped[str] = mapped_column(String(16), nullable=False, default="PNG")
    processing_status: Mapped[str] = mapped_column(String(16), nullable=False, default="PENDING")

    galaxy: Mapped["Galaxy"] = relationship(back_populates="assets")


class Valuation(Base):
    __tablename__ = "valuation"

    galaxy_id: Mapped[int] = mapped_column(ForeignKey("galaxy.galaxy_id", ondelete="CASCADE"), primary_key=True)
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True, server_default=func.clock_timestamp()
    )
    class_id: Mapped[int] = mapped_column(ForeignKey("galaxy_class.class_id", ondelete="RESTRICT"), nullable=False, default=0)
    base_price_usd: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    scarcity_multiplier: Mapped[Decimal] = mapped_column(Numeric(5, 3), nullable=False, default=Decimal("1.000"))
    price_usd: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    galaxy: Mapped["Galaxy"] = relationship(back_populates="valuations")
    galaxy_class: Mapped["GalaxyClass"] = relationship()


class Customer(Base):
    __tablename__ = "customer"

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())

    orders: Mapped[list["CustomerOrder"]] = relationship(
        back_populates="customer", order_by="desc(CustomerOrder.ordered_at)"
    )


class CustomerOrder(Base):
    __tablename__ = "customer_order"

    order_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customer.customer_id", ondelete="RESTRICT"), nullable=False)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    ordered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())

    customer: Mapped["Customer"] = relationship(back_populates="orders")
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_item"

    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("customer_order.order_id", ondelete="RESTRICT"), nullable=False)
    galaxy_id: Mapped[int] = mapped_column(ForeignKey("galaxy.galaxy_id", ondelete="RESTRICT"), unique=True, nullable=False)
    certification_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    price_usd: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)

    order: Mapped["CustomerOrder"] = relationship(back_populates="items")
    galaxy: Mapped["Galaxy"] = relationship(back_populates="order_item")