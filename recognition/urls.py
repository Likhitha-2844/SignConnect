
from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),

    path("recognize_frame/", views.recognize_frame, name="recognize_frame"),
    path("video_feed/", views.video_feed, name="video_feed"),
    path("translate/", views.translate, name="translate"),
    path("speak/", views.speak, name="speak"),
    path("status/", views.system_status, name="system_status"),

    path(
        "models/hand_landmarker.task",
        views.serve_hand_landmarker,
        name="hand_landmarker_task",
    ),

    path("api/status/", views.system_status, name="api_status"),

    # Authentication
    path("api/auth/register/", views.auth_register, name="api_auth_register"),
    path("api/auth/login/", views.auth_login, name="api_auth_login"),
    path("api/auth/me/", views.auth_me, name="api_auth_me"),

    # Static A-Z recognition
    path(
        "api/recognize/landmarks/",
        views.recognize_landmarks,
        name="api_recognize_landmarks",
    ),
    path(
        "api/recognize/frame/",
        views.recognize_frame,
        name="api_recognize_frame",
    ),

    # Translation and speech
    path("api/translate/", views.translate, name="api_translate"),
    path("api/speak/", views.speak, name="api_speak"),

    # Conversation history
    path(
        "api/conversations/",
        views.conversations_list_create,
        name="api_conversations",
    ),
    path(
        "api/conversations/<int:pk>/",
        views.conversation_detail,
        name="api_conversation_detail",
    ),

    # Feedback
    path("api/feedback/", views.feedback_list_create, name="api_feedback"),
    path(
        "api/feedback/<int:pk>/",
        views.feedback_detail,
        name="api_feedback_detail",
    ),

    # Vocabulary
    path("api/vocabulary/", views.vocabulary_list_create, name="api_vocabulary"),
    path(
        "api/vocabulary/<int:pk>/",
        views.vocabulary_detail,
        name="api_vocabulary_detail",
    ),

    # Languages
    path("api/languages/", views.languages_list_create, name="api_languages"),
    path(
        "api/languages/<int:pk>/",
        views.language_detail,
        name="api_language_detail",
    ),

    # Admin management
    path("api/admin/users/", views.admin_users_list, name="api_admin_users"),
    path(
        "api/admin/users/<int:pk>/",
        views.admin_user_detail,
        name="api_admin_user_detail",
    ),
    path("api/admin/reports/", views.admin_reports, name="api_admin_reports"),
    path(
        "api/admin/reports/download/",
        views.admin_reports_download,
        name="api_admin_reports_download",
    ),

    # Static A-Z dataset management
    path(
        "api/admin/dataset/",
        views.admin_dataset_summary,
        name="api_admin_dataset",
    ),
    path(
        "api/admin/dataset/sample/",
        views.admin_dataset_add_sample,
        name="api_admin_dataset_sample",
    ),
    path(
        "api/admin/dataset/train/",
        views.admin_dataset_train,
        name="api_admin_dataset_train",
    ),
    path(
        "api/admin/dataset/<str:label>/",
        views.admin_dataset_delete,
        name="api_admin_dataset_delete",
    ),
]
