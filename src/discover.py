"""Discovery: mapea connections / catalogos / esquemas / cubos / dimensiones / medidas
del Saiku del SRI.

Genera `data/catalog.json` con toda la metadata, que luego usa extract.py
para construir el MDX del formulario 104.

Uso:
    python -m src.discover
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from .client import SaikuClient, SaikuConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


def main() -> None:
    load_dotenv()
    cfg = SaikuConfig(
        base_url=os.environ.get("SAIKU_BASE_URL", "").rstrip("/"),
        user=os.environ.get("SAIKU_USER", "admin"),
        password=os.environ.get("SAIKU_PASSWORD", "admin"),
    )
    client = SaikuClient(cfg)
    client.login()

    connections = client.discover()
    out: list[dict] = []
    for conn in connections:
        conn_name = conn.get("name")
        log.info("Connection: %s", conn_name)
        for cat in conn.get("catalogs", []):
            cat_name = cat.get("name")
            for sch in cat.get("schemas", []):
                sch_name = sch.get("name")
                for cube in sch.get("cubes", []):
                    cube_name = cube.get("name")
                    log.info("  Cubo: %s (cat=%s sch=%s)", cube_name, cat_name, sch_name)
                    entry = {
                        "connection": conn_name,
                        "catalog": cat_name,
                        "schema": sch_name,
                        "cube": cube_name,
                        "cubeUniqueName": cube.get("uniqueName"),
                        "dimensions": [],
                        "measures": [],
                    }
                    try:
                        entry["dimensions"] = client.dimensions(conn_name, cat_name, sch_name, cube_name)
                        entry["measures"] = client.measures(conn_name, cat_name, sch_name, cube_name)
                    except Exception as e:
                        log.warning("    metadata falló: %s", e)
                    out.append(entry)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cubes": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Catálogo escrito en %s", OUT)

    print("\n=== Resumen ===")
    for c in out:
        print(f"\nCubo: {c['cube']}  (connection={c['connection']}, catalog={c['catalog']}, schema={c['schema']})")
        print(f"   dimensiones ({len(c['dimensions'])}): " + ", ".join(d.get("name", "?") for d in c["dimensions"]))
        print(f"   medidas    ({len(c['measures'])}): " + ", ".join(m.get("name", "?") for m in c["measures"]))


if __name__ == "__main__":
    main()
