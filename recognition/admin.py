from django.contrib import admin
from .models import (
    ConversationHistory,
    Language,
    PredictionFeedback,
    SignVocabulary,
    UserProfile,
)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "role", "preferred_language", "created_at")
    list_filter = ("role", "preferred_language")


@admin.register(Language)
class LanguageAdmin(admin.ModelAdmin):
    list_display = ("name", "code", "native_name", "speech_locale", "is_active")
    list_filter = ("is_active",)


@admin.register(SignVocabulary)
class SignVocabularyAdmin(admin.ModelAdmin):
    list_display = ("label", "category", "hand_type", "sample_count", "is_active", "updated_at")
    list_filter = ("category", "hand_type", "is_active")
    search_fields = ("label", "description")


@admin.register(ConversationHistory)
class ConversationHistoryAdmin(admin.ModelAdmin):
    list_display = ("recognized_text", "target_language", "avg_confidence", "user", "created_at")
    list_filter = ("target_language", "created_at")


@admin.register(PredictionFeedback)
class PredictionFeedbackAdmin(admin.ModelAdmin):
    list_display = ("predicted_label", "corrected_label", "confidence", "status", "user", "created_at")
    list_filter = ("status",)
