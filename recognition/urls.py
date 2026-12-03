from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("recognize_frame/", views.recognize_frame, name="recognize_frame"),
    path("video_feed/", views.video_feed, name="video_feed"),
    path("translate/", views.translate, name="translate"),
    path("speak/", views.speak, name="speak"),
    path("status/", views.system_status, name="system_status"),
    path("models/hand_landmarker.task", views.serve_hand_landmarker, name="hand_landmarker_task"),

    path("api/status/", views.system_status, name="api_status"),
    path("api/auth/register/", views.auth_register, name="api_auth_register"),
    path("api/auth/login/", views.auth_login, name="api_auth_login"),
    path("api/auth/me/", views.auth_me, name="api_auth_me"),

    path("api/recognize/landmarks/", views.recognize_landmarks, name="api_recognize_landmarks"),
    path("api/recognize/sequence/", views.recognize_sequence, name="api_recognize_sequence"),
    path("api/admin/bilstm/dataset/", views.admin_bilstm_dataset_summary, name="api_admin_bilstm_dataset"),
    path("api/admin/bilstm/sequences/", views.admin_bilstm_add_sequence, name="api_admin_bilstm_sequences"),
    path("api/admin/bilstm/dataset/<str:label>/", views.admin_bilstm_delete_dataset, name="api_admin_bilstm_delete"),
    path("api/admin/bilstm/train/", views.admin_bilstm_train, name="api_admin_bilstm_train"),
    path("api/recognize/frame/", views.recognize_frame, name="api_recognize_frame"),
    path("api/translate/", views.translate, name="api_translate"),
    path("api/speak/", views.speak, name="api_speak"),

    path("api/conversations/", views.conversations_list_create, name="api_conversations"),
    path("api/conversations/<int:pk>/", views.conversation_detail, name="api_conversation_detail"),

    path("api/feedback/", views.feedback_list_create, name="api_feedback"),
    path("api/feedback/<int:pk>/", views.feedback_detail, name="api_feedback_detail"),

    path("api/vocabulary/", views.vocabulary_list_create, name="api_vocabulary"),
    path("api/vocabulary/<int:pk>/", views.vocabulary_detail, name="api_vocabulary_detail"),

    path("api/languages/", views.languages_list_create, name="api_languages"),
    path("api/languages/<int:pk>/", views.language_detail, name="api_language_detail"),

    path("api/admin/users/", views.admin_users_list, name="api_admin_users"),
    path("api/admin/users/<int:pk>/", views.admin_user_detail, name="api_admin_user_detail"),
    path("api/admin/reports/", views.admin_reports, name="api_admin_reports"),
    path("api/admin/reports/download/", views.admin_reports_download, name="api_admin_reports_download"),
    path("api/admin/dataset/", views.admin_dataset_summary, name="api_admin_dataset"),
    path("api/admin/dataset/sample/", views.admin_dataset_add_sample, name="api_admin_dataset_sample"),
    path("api/admin/dataset/train/", views.admin_dataset_train, name="api_admin_dataset_train"),
    path("api/admin/dataset/<str:label>/", views.admin_dataset_delete, name="api_admin_dataset_delete"),
]

