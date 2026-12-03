from django.contrib import admin
from django.urls import include, path, re_path
from rest_framework_simplejwt.views import TokenRefreshView
from recognition import views as recognition_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/auth/refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("", include("recognition.urls")),
    re_path(r"^(?!api/|admin/|static/|models/).*$", recognition_views.index),
]
