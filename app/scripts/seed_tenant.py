from __future__ import annotations

import argparse
import asyncio

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.models import Tenant
from app.security.auth import generate_api_key


async def seed_tenant(name: str, rate_limit_rpm: int) -> None:
    """Create a tenant row using admin DB credentials and print the one-time API key."""
    settings = get_settings()
    admin_url = settings.database_admin_url or settings.database_url
    engine = create_async_engine(admin_url, future=True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    raw_key, key_hash = generate_api_key()
    async with factory() as session:
        async with session.begin():
            tenant = Tenant(
                name=name,
                api_key_hash=key_hash,
                rate_limit_rpm=rate_limit_rpm,
            )
            session.add(tenant)
            await session.flush()
            tenant_id = tenant.id

    await engine.dispose()
    print(f"Tenant created: id={tenant_id} name={name} rate_limit_rpm={rate_limit_rpm}")
    print(f"API Key (save now, shown once): {raw_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new Verity tenant and API key.")
    parser.add_argument("--name", required=True, help="Human-readable tenant name")
    parser.add_argument("--rpm", type=int, default=60, help="Requests per minute limit")
    args = parser.parse_args()
    asyncio.run(seed_tenant(args.name, args.rpm))


if __name__ == "__main__":
    main()
