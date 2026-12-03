"""
Database models for Multilingual Sign Language Recognition & Speech Conversion System.
"""

from django.conf import settings
from django.db import models


class UserProfile(models.Model):
    ROLE_SIGNER = "signer"
    ROLE_LISTENER = "listener"
    ROLE_ADMIN = "admin"
    ROLE_CHOICES = [
        (ROLE_SIGNER, "Signer"),
        (ROLE_LISTENER, "Listener"),
        (ROLE_ADMIN, "Admin"),
    ]

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default=ROLE_SIGNER)
    preferred_language = models.CharField(max_length=50, default="Hindi")
    full_name = models.CharField(max_length=120, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} ({self.role})"


class Language(models.Model):
    name = models.CharField(max_length=64, unique=True)
    code = models.CharField(max_length=16, unique=True)
    native_name = models.CharField(max_length=64)
    speech_locale = models.CharField(max_length=20, default="en-IN")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return f"{self.name} ({self.native_name})"


class SignVocabulary(models.Model):
    CATEGORY_ALPHABET = "alphabet"
    CATEGORY_WORD = "word"
    CATEGORY_PHRASE = "phrase"
    CATEGORY_CHOICES = [
        (CATEGORY_ALPHABET, "Alphabet"),
        (CATEGORY_WORD, "Word"),
        (CATEGORY_PHRASE, "Phrase"),
    ]

    HAND_ONE = "one-handed"
    HAND_TWO = "two-handed"
    HAND_DYNAMIC = "dynamic"
    HAND_CHOICES = [
        (HAND_ONE, "One-Handed"),
        (HAND_TWO, "Two-Handed"),
        (HAND_DYNAMIC, "Dynamic Motion"),
    ]

    label = models.CharField(max_length=64, unique=True)
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES, default=CATEGORY_ALPHABET)
    hand_type = models.CharField(max_length=20, choices=HAND_CHOICES, default=HAND_TWO)
    description = models.TextField(blank=True, default="")
    sample_count = models.PositiveIntegerField(default=20)
    is_active = models.BooleanField(default=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="vocabulary_entries",
    )
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["category", "label"]

    def __str__(self):
        return f"{self.label} [{self.category}]"


class ConversationHistory(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="conversations",
    )
    recognized_text = models.TextField()
    translated_text = models.TextField(blank=True, default="")
    target_language = models.CharField(max_length=64, default="Hindi")
    signs_sequence = models.JSONField(default=list, blank=True)
    avg_confidence = models.FloatField(default=0.0)
    low_confidence_confirmed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.recognized_text[:30]} -> {self.target_language}"


class PredictionFeedback(models.Model):
    STATUS_PENDING = "pending"
    STATUS_APPROVED = "approved"
    STATUS_REJECTED = "rejected"
    STATUS_CHOICES = [
        (STATUS_PENDING, "Pending Review"),
        (STATUS_APPROVED, "Approved for Retraining"),
        (STATUS_REJECTED, "Rejected"),
    ]

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="submitted_feedback",
    )
    predicted_label = models.CharField(max_length=64)
    corrected_label = models.CharField(max_length=64)
    confidence = models.FloatField(default=0.0)
    sentence_context = models.CharField(max_length=255, blank=True, default="")
    landmarks_json = models.JSONField(default=list, blank=True)
    notes = models.TextField(blank=True, default="")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reviewed_feedback",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.predicted_label} -> {self.corrected_label} ({self.status})"
