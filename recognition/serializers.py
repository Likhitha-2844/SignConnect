"""DRF Serializers for Auth, Vocabulary, Languages, Conversations, and Feedback."""

from django.contrib.auth import get_user_model
from rest_framework import serializers

from .models import (
    ConversationHistory,
    Language,
    PredictionFeedback,
    SignVocabulary,
    UserProfile,
)

User = get_user_model()


class UserSummarySerializer(serializers.ModelSerializer):
    role = serializers.SerializerMethodField()
    preferred_language = serializers.SerializerMethodField()
    full_name = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = ["id", "username", "email", "full_name", "role", "preferred_language", "date_joined", "is_active"]

    def get_role(self, obj):
        if obj.is_superuser or obj.is_staff:
            return UserProfile.ROLE_ADMIN
        profile = getattr(obj, "profile", None)
        return profile.role if profile else UserProfile.ROLE_SIGNER

    def get_preferred_language(self, obj):
        profile = getattr(obj, "profile", None)
        return profile.preferred_language if profile else "Hindi"

    def get_full_name(self, obj):
        profile = getattr(obj, "profile", None)
        return (profile.full_name if profile and profile.full_name else obj.get_full_name()) or obj.username


class RegisterSerializer(serializers.Serializer):
    username = serializers.CharField(max_length=150)
    email = serializers.EmailField(required=False, allow_blank=True)
    password = serializers.CharField(write_only=True, min_length=6)
    full_name = serializers.CharField(required=False, allow_blank=True, max_length=120)
    role = serializers.ChoiceField(
        choices=[UserProfile.ROLE_SIGNER, UserProfile.ROLE_LISTENER],
        default=UserProfile.ROLE_SIGNER,
    )
    preferred_language = serializers.CharField(required=False, default="Hindi", max_length=50)

    def validate_username(self, value):
        if User.objects.filter(username__iexact=value).exists():
            raise serializers.ValidationError("Username already exists.")
        return value

    def create(self, validated_data):
        user = User.objects.create_user(
            username=validated_data["username"],
            email=validated_data.get("email", ""),
            password=validated_data["password"],
        )
        UserProfile.objects.create(
            user=user,
            role=validated_data.get("role", UserProfile.ROLE_SIGNER),
            preferred_language=validated_data.get("preferred_language", "Hindi"),
            full_name=validated_data.get("full_name", ""),
        )
        return user


class LanguageSerializer(serializers.ModelSerializer):
    class Meta:
        model = Language
        fields = ["id", "name", "code", "native_name", "speech_locale", "is_active", "created_at"]


class SignVocabularySerializer(serializers.ModelSerializer):
    created_by_username = serializers.CharField(source="created_by.username", read_only=True)

    class Meta:
        model = SignVocabulary
        fields = [
            "id",
            "label",
            "category",
            "hand_type",
            "description",
            "sample_count",
            "is_active",
            "created_by_username",
            "updated_at",
        ]


class ConversationHistorySerializer(serializers.ModelSerializer):
    username = serializers.SerializerMethodField()

    class Meta:
        model = ConversationHistory
        fields = [
            "id",
            "username",
            "recognized_text",
            "translated_text",
            "target_language",
            "signs_sequence",
            "avg_confidence",
            "low_confidence_confirmed",
            "created_at",
        ]

    def get_username(self, obj):
        return obj.user.username if obj.user else "Guest"


class PredictionFeedbackSerializer(serializers.ModelSerializer):
    username = serializers.SerializerMethodField()
    reviewed_by_username = serializers.SerializerMethodField()

    class Meta:
        model = PredictionFeedback
        fields = [
            "id",
            "username",
            "predicted_label",
            "corrected_label",
            "confidence",
            "sentence_context",
            "landmarks_json",
            "notes",
            "status",
            "reviewed_by_username",
            "created_at",
            "reviewed_at",
        ]
        read_only_fields = ["status", "reviewed_by_username", "created_at", "reviewed_at"]

    def get_username(self, obj):
        return obj.user.username if obj.user else "Guest"

    def get_reviewed_by_username(self, obj):
        return obj.reviewed_by.username if obj.reviewed_by else None
