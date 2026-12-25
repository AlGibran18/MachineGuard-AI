"""Decide what a visitor may do when the dashboard is published on the internet."""

import os
import secrets
from threading import Lock

import streamlit as st

from src.api.security import RateLimiter, network_address


PUBLIC_DOMAIN = "MACHINEGUARD_PUBLIC_DOMAIN"
SESSION_LIMIT = "MACHINEGUARD_LIMIT_BY_SESSION"
VISITOR_REQUESTS_PER_MINUTE = 240


class VisitorLimiter:
    """Share one limiter between the script threads of all sessions."""

    def __init__(self) -> None:
        self.limiter, self.lock = RateLimiter(VISITOR_REQUESTS_PER_MINUTE), Lock()

    def wait(self, visitor: str, cost: int) -> float:
        with self.lock:
            return self.limiter.wait(visitor, cost=cost)


@st.cache_resource(show_spinner=False)
def visitor_limiter() -> VisitorLimiter:
    return VisitorLimiter()


def is_public() -> bool:
    return bool(os.getenv(PUBLIC_DOMAIN))


def _secrets(section: str) -> dict:
    """Read one section of the secrets file. A missing or damaged file gives nobody extra access."""
    try:
        return dict(st.secrets.get(section, {}))
    except (OSError, ValueError, TypeError):
        return {}


def login_available() -> bool:
    return bool(_secrets("auth"))


def signed_in_email() -> str | None:
    user = st.user.to_dict()
    return str(user.get("email") or "") if user.get("is_logged_in") else None


def is_owner() -> bool:
    """Accept only a verified address that is listed on the server."""
    email, listed = signed_in_email(), _secrets("owner").get("emails", [])
    if not email or isinstance(listed, str) or st.user.to_dict().get("email_verified") is not True:
        return False
    return email.casefold() in {str(item).casefold() for item in listed}


def can_write() -> bool:
    """Everyone may save results on a private dashboard. On a public one, only the owner may."""
    return not is_public() or is_owner()


def visitor_address() -> str:
    """Return the address that the reverse proxy saw. The proxy replaces any value that a visitor sends."""
    if os.getenv(SESSION_LIMIT):
        # The proxy of a hosted platform may hide the address, and then all visitors would share one limit.
        return st.session_state.setdefault("visitor", f"session {secrets.token_hex(8)}")
    forwarded = st.context.headers.get("X-Forwarded-For") or ""
    return network_address(forwarded.rsplit(",", 1)[-1].strip() or "unknown")


def show_account() -> None:
    """Show the guest notice and the owner sign-in in the sidebar of a public dashboard."""
    if not is_public():
        return
    st.divider()
    email = signed_in_email()
    if is_owner():
        st.caption(":material/verified_user: Signed in as the owner")
    elif email is None:
        st.caption(":material/visibility: Guest mode. You can explore and analyze, and your results are not saved.")
    else:
        st.caption(":material/visibility: Guest mode. This account is not the owner of the demo.")
    if email is not None:
        st.button("Sign out", icon=":material/logout:", width="stretch", on_click=st.logout)
    elif login_available():
        st.button("Owner sign in", icon=":material/login:", width="stretch", on_click=st.login)
