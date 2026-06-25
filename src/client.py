"""Cliente REST para el Saiku del SRI (Pentaho / Mondrian olap4j).

Esta instalación es un Saiku embebido (API tipo 2.x): las consultas se arman
con el *query model* (QM), colocando dimensiones en los ejes y seleccionando
niveles/miembros. El servidor genera el MDX y lo ejecuta.

Flujo:
    login()
    create_query(name, ...)
    add_dimension(name, axis, dimension)            # POST
    set_selections(name, axis, dimension, sels)     # PUT  (form 'selections')
    result_flattened(name)                          # GET  -> cellset
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from urllib.parse import quote

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)


@dataclass
class SaikuConfig:
    base_url: str
    user: str = "admin"
    password: str = "admin"
    timeout: int = 120


def level_selection(hierarchy: str, level_unique: str) -> dict:
    """Incluye todos los miembros de un nivel."""
    return {"hierarchy": hierarchy, "uniquename": level_unique, "type": "level", "action": "add"}


def member_selection(hierarchy: str, member_unique: str) -> dict:
    """Incluye un miembro puntual (p. ej. una medida)."""
    return {"hierarchy": hierarchy, "uniquename": member_unique, "type": "member", "action": "add"}


class SaikuClient:
    def __init__(self, cfg: SaikuConfig) -> None:
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "sri-saiku-extractor/0.1 (tesis)",
                "Accept": "application/json",
            }
        )

    def _url(self, path: str) -> str:
        return self.cfg.base_url + path

    def login(self) -> None:
        r = self.session.post(
            self._url("/rest/saiku/session"),
            data={"username": self.cfg.user, "password": self.cfg.password},
            timeout=self.cfg.timeout,
        )
        r.raise_for_status()
        log.info("Login OK (%s)", r.status_code)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=10))
    def _get_json(self, path: str):
        r = self.session.get(self._url(path), timeout=self.cfg.timeout)
        r.raise_for_status()
        return r.json()

    # --- metadata ---
    def discover(self) -> list[dict]:
        return self._get_json("/rest/saiku/api/discover")

    def dimensions(self, connection: str, catalog: str, schema: str, cube: str) -> list[dict]:
        p = f"/rest/saiku/api/discover/{quote(connection)}/{quote(catalog)}/{quote(schema)}/{quote(cube)}/dimensions"
        return self._get_json(p)

    def measures(self, connection: str, catalog: str, schema: str, cube: str) -> list[dict]:
        p = f"/rest/saiku/api/discover/{quote(connection)}/{quote(catalog)}/{quote(schema)}/{quote(cube)}/measures"
        return self._get_json(p)

    # --- query model ---
    def create_query(self, name: str, connection: str, catalog: str, schema: str, cube: str) -> dict:
        r = self.session.post(
            self._url(f"/rest/saiku/api/query/{quote(name)}"),
            data={"connection": connection, "catalog": catalog, "schema": schema, "cube": cube},
            timeout=self.cfg.timeout,
        )
        r.raise_for_status()
        return r.json()

    def add_dimension(self, name: str, axis: str, dimension: str) -> None:
        r = self.session.post(
            self._url(f"/rest/saiku/api/query/{quote(name)}/axis/{axis}/dimension/{quote(dimension)}"),
            timeout=self.cfg.timeout,
        )
        r.raise_for_status()

    def set_selections(self, name: str, axis: str, dimension: str, selections: list[dict]) -> None:
        r = self.session.put(
            self._url(f"/rest/saiku/api/query/{quote(name)}/axis/{axis}/dimension/{quote(dimension)}"),
            data={"selections": json.dumps(selections)},
            timeout=self.cfg.timeout,
        )
        r.raise_for_status()

    def get_mdx(self, name: str) -> str:
        return self._get_json(f"/rest/saiku/api/query/{quote(name)}").get("mdx", "")

    def result_flattened(self, name: str) -> dict:
        return self._get_json(f"/rest/saiku/api/query/{quote(name)}/result/flattened")

    def delete_query(self, name: str) -> None:
        try:
            self.session.delete(self._url(f"/rest/saiku/api/query/{quote(name)}"), timeout=self.cfg.timeout)
        except Exception:
            pass
