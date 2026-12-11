from django.urls import path
from rest_framework_simplejwt.views import TokenRefreshView

from .views import LoginView, TenantContextView

urlpatterns = [
    path("login/", LoginView.as_view(), name="login"),
    path("refresh/", TokenRefreshView.as_view(), name="token-refresh"),
    path("context/", TenantContextView.as_view(), name="tenant-context"),
]
