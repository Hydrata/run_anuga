"""HTTP helper for control-server callbacks.

Used by:

* ``_handoff.py::report_resource_summary`` and
  ``_handoff.py::emit_early_resource_partial`` — they build the
  ``X-Internal-Token`` Session this module owns and hand it to
  ``gn_anuga.batch_common.emit`` for POST
  /api/v2/anuga/jobs/resource-report/. The resource ledger is a SEPARATE
  channel from the telemetry protocol and was never tombstoned.

TASK-2681 (epic 2662 W4.1) removed ``HydrataCallback`` (/log/ + /progress/)
and ``update_web_interface`` (the V1 PATCH path); TASK-2692 (W5) removed the
last three — ``_handoff.report_result`` / ``report_error`` and
``run.py::_report_run_error``, which POSTed
/api/v2/anuga/runs/<id>/{process-result,error}/ — along with their server
routes. Everything a container reports about its own lifecycle now rides
``gn_anuga.batch_common.telemetry_client`` (stdlib ``urllib``, not this
module) to ``POST /api/v2/tasks/processes/<uuid>/events/``.

Only ``make_internal_session`` lives here now: ``post_to_control_server``, the
generic POST/PATCH helper nothing adopted, was deleted (TASK-5135).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter

if TYPE_CHECKING:  # pragma: no cover — typing only
    import requests

logger = logging.getLogger(__name__)
install_mname_filter(logger)  # TASK-1276: stamp mname/lnum for anuga's root formatter


def make_internal_session(token: str) -> "requests.Session":
    """Return a Session with ``X-Internal-Token`` set to ``token`` (RAW, no Bearer prefix).

    ``IsInternalComputeCaller`` in ``apps/gn_anuga/permissions.py`` reads the
    header verbatim, so a ``Bearer`` prefix would 401. Caller owns close().
    """
    requests = import_optional("requests")
    session = requests.Session()
    session.headers['X-Internal-Token'] = token
    return session
