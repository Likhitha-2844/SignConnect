"""Role-based permission helpers for Signer, Listener, and Admin users."""

from rest_framework.permissions import BasePermission


def get_user_role(user) -> str:
    if not user or not user.is_authenticated:
        return "guest"
    if user.is_superuser or user.is_staff:
        return "admin"
    profile = getattr(user, "profile", None)
    return profile.role if profile else "signer"


class IsAdminRole(BasePermission):
    """Allows access only to Admin users (role='admin', is_staff, or is_superuser)."""

    def has_permission(self, request, view):
        return bool(request.user and request.user.is_authenticated and get_user_role(request.user) == "admin")
