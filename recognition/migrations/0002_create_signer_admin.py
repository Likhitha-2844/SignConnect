
import os

from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.db import migrations


def create_signer_admin(apps, schema_editor):
    username = os.environ.get("SIGNCONNECT_ADMIN_USERNAME")
    password = os.environ.get("SIGNCONNECT_ADMIN_PASSWORD")

    if not username or not password:
        raise RuntimeError(
            "Set SIGNCONNECT_ADMIN_USERNAME and "
            "SIGNCONNECT_ADMIN_PASSWORD in Render Environment."
        )

    app_label, model_name = settings.AUTH_USER_MODEL.split(".")
    User = apps.get_model(app_label, model_name)
    UserProfile = apps.get_model("recognition", "UserProfile")

    user = User.objects.filter(username__iexact=username).first()

    if user is None:
        user = User(username=username)

    user.username = username
    user.password = make_password(password)
    user.is_active = True
    user.is_staff = True
    user.is_superuser = True
    user.save()

    UserProfile.objects.update_or_create(
        user_id=user.pk,
        defaults={
            "role": "admin",
            "full_name": "Signer",
        },
    )


class Migration(migrations.Migration):

    dependencies = [
        ("recognition", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(
            create_signer_admin,
            migrations.RunPython.noop,
        ),
    ]
