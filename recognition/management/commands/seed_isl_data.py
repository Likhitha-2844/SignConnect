from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from recognition.models import (
    ConversationHistory,
    Language,
    PredictionFeedback,
    SignVocabulary,
    UserProfile,
)

User = get_user_model()

ONE_HANDED = {"C", "I", "L", "O", "U", "V"}
DYNAMIC = {"J", "Z"}

ALPHABET_NOTES = {
    "A": "Two-handed ISLRTC 'A': fists closed with thumbs upright touching tip-to-tip.",
    "B": "Two-handed ISLRTC 'B': curved thumb and index loops touching side-by-side.",
    "C": "One-handed ISLRTC 'C': thumb and fingers curved in a C arc.",
    "D": "Two-handed ISLRTC 'D': one index upright, other hand curves thumb & index into a D loop.",
    "E": "Two-handed ISLRTC 'E': two slanted index fingers meeting/crossing near apex.",
    "F": "Two-handed ISLRTC 'F': index and middle fingers of both hands crossed diagonally.",
    "G": "Two-handed ISLRTC 'G': closed fists stacked one on top of the other.",
    "H": "Two-handed ISLRTC 'H': open flat palms sliding across each other.",
    "I": "One-handed ISLRTC 'I': index finger pointing near the cheek/face.",
    "J": "Two-handed/Dynamic ISLRTC 'J': index traces onto open palm with downward hook motion.",
    "K": "Two-handed ISLRTC 'K': one index upright, other index crooked touching mid-shaft.",
    "L": "One-handed ISLRTC 'L': thumb and index extended at 90 degrees.",
    "M": "Two-handed ISLRTC 'M': three fingers (index, middle, ring) placed on opposite open palm.",
    "N": "Two-handed ISLRTC 'N': two fingers (index, middle) placed on opposite open palm.",
    "O": "One-handed ISLRTC 'O': fingertips meet thumb tip forming a closed circle.",
    "P": "Two-handed ISLRTC 'P': thumb-index circle touching upper part of upright index.",
    "Q": "Two-handed ISLRTC 'Q': thumb-index ring with opposite index hooked into lower edge.",
    "R": "Two-handed ISLRTC 'R': hooked index finger resting on opposite open palm.",
    "S": "Two-handed ISLRTC 'S': pinky fingers of both fists interlocked together.",
    "T": "Two-handed ISLRTC 'T': horizontal index resting across tip of upright index.",
    "U": "One-handed ISLRTC 'U': index and pinky extended upright, middle & ring curled.",
    "V": "One-handed ISLRTC 'V': index and middle fingers spread in a V shape.",
    "W": "Two-handed ISLRTC 'W': fingers of both hands spread and interlocked diagonally.",
    "X": "Two-handed ISLRTC 'X': both index fingers extended and crossed like an X.",
    "Y": "Two-handed ISLRTC 'Y': opposite index points into crotch of open thumb-index fork.",
    "Z": "Two-handed/Dynamic ISLRTC 'Z': horizontal flat palm against upright palm (or zig-zag stroke).",
}

EXTRA_SIGNS = [
    ("HELLO", "word", "one-handed", "Open palm wave greeting"),
    ("THANK YOU", "phrase", "one-handed", "Fingertips from chin moving forward"),
    ("YES", "word", "one-handed", "Closed fist nodding downward"),
    ("NO", "word", "one-handed", "Index and middle finger tap thumb"),
    ("HELP", "word", "two-handed", "Fist resting on open palm lifted upward"),
    ("PLEASE", "word", "one-handed", "Flat hand circling over chest"),
    ("SORRY", "word", "one-handed", "Closed fist circling over chest"),
    ("WATER", "word", "one-handed", "W-handshape tapping near chin"),
    ("FOOD", "word", "one-handed", "Pinched fingers brought toward mouth"),
    ("DOCTOR", "word", "two-handed", "Two fingers tapping wrist pulse"),
    ("HOSPITAL", "word", "two-handed", "Cross sign traced on upper arm"),
    ("SCHOOL", "word", "two-handed", "Clapping flat palms twice"),
    ("GOOD", "word", "one-handed", "Thumbs up or hand forward from chin"),
    ("MORNING", "word", "two-handed", "Rising forearm from flat palm"),
    ("GOOD MORNING", "phrase", "two-handed", "Greeting phrase combining GOOD + MORNING"),
    ("HOW ARE YOU", "phrase", "two-handed", "Curved palms rolling outward to point"),
    ("MY NAME IS", "phrase", "two-handed", "Chest tap followed by two-finger tap"),
    ("STOP", "word", "two-handed", "Flat hand chopping onto open palm"),
    ("WAIT", "word", "two-handed", "Open palms facing up with wiggling fingers"),
    ("LOVE", "word", "two-handed", "Crossed arms over chest"),
    ("FAMILY", "word", "two-handed", "F-hands circling to meet"),
    ("FRIEND", "word", "two-handed", "Interlocked index fingers"),
    ("HOME", "word", "two-handed", "Fingertips forming roof shape"),
    ("BALL", "word", "two-handed", "Curved hands holding spherical shape"),
]


class Command(BaseCommand):
    help = "Seeds Languages, 50-sign ISL Vocabulary, Demo Users, and Sample Analytics Data."

    def handle(self, *args, **options):
        languages = [
            ("English", "en", "English", "en-IN"),
            ("Hindi", "hi", "हिन्दी", "hi-IN"),
            ("Kannada", "kn", "ಕನ್ನಡ", "kn-IN"),
            ("Tamil", "ta", "தமிழ்", "ta-IN"),
            ("Telugu", "te", "తెలుగు", "te-IN"),
        ]
        for name, code, native_name, locale in languages:
            Language.objects.get_or_create(
                name=name,
                defaults={
                    "code": code,
                    "native_name": native_name,
                    "speech_locale": locale,
                    "is_active": True,
                },
            )

        # Enforce a single admin account: username 'Signer' / password 'Signer123'
        User.objects.filter(username__in=["admin", "signer"]).delete()
        for extra_admin in User.objects.filter(is_superuser=True).exclude(username="Signer"):
            extra_admin.is_superuser = False
            extra_admin.is_staff = False
            extra_admin.save(update_fields=["is_superuser", "is_staff"])
        UserProfile.objects.filter(role=UserProfile.ROLE_ADMIN).exclude(user__username="Signer").update(
            role=UserProfile.ROLE_SIGNER
        )

        admin_user, _ = User.objects.get_or_create(
            username="Signer",
            defaults={"email": "signer-admin@isl.local"},
        )
        admin_user.set_password("Signer123")
        admin_user.is_staff = True
        admin_user.is_superuser = True
        admin_user.is_active = True
        admin_user.save()
        admin_profile, _ = UserProfile.objects.get_or_create(
            user=admin_user,
            defaults={
                "role": UserProfile.ROLE_ADMIN,
                "preferred_language": "English",
                "full_name": "Signer (Admin)",
            },
        )
        if admin_profile.role != UserProfile.ROLE_ADMIN:
            admin_profile.role = UserProfile.ROLE_ADMIN
            admin_profile.save(update_fields=["role"])

        listener_user, created = User.objects.get_or_create(
            username="listener",
            defaults={"email": "listener@isl.local"},
        )
        if created:
            listener_user.set_password("Listener@123")
            listener_user.is_staff = False
            listener_user.is_superuser = False
            listener_user.save()
        UserProfile.objects.get_or_create(
            user=listener_user,
            defaults={
                "role": UserProfile.ROLE_LISTENER,
                "preferred_language": "Kannada",
                "full_name": "Meera (Listener)",
            },
        )
        signer_user = admin_user

        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if ch in DYNAMIC:
                htype = SignVocabulary.HAND_DYNAMIC
            elif ch in ONE_HANDED:
                htype = SignVocabulary.HAND_ONE
            else:
                htype = SignVocabulary.HAND_TWO
            desc = ALPHABET_NOTES.get(ch, f"Indian Sign Language alphabet '{ch}' ({htype} sign).")
            SignVocabulary.objects.update_or_create(
                label=ch,
                defaults={
                    "category": SignVocabulary.CATEGORY_ALPHABET,
                    "hand_type": htype,
                    "description": desc,
                    "sample_count": 40,
                    "is_active": True,
                    "created_by": admin_user,
                },
            )

        for label, category, htype, desc in EXTRA_SIGNS:
            SignVocabulary.objects.get_or_create(
                label=label,
                defaults={
                    "category": category,
                    "hand_type": htype,
                    "description": desc,
                    "sample_count": 15,
                    "is_active": True,
                    "created_by": admin_user,
                },
            )

        if ConversationHistory.objects.count() == 0:
            ConversationHistory.objects.bulk_create(
                [
                    ConversationHistory(
                        user=signer_user,
                        recognized_text="HELLO",
                        translated_text="नमस्ते",
                        target_language="Hindi",
                        signs_sequence=["H", "E", "L", "L", "O"],
                        avg_confidence=94.2,
                    ),
                    ConversationHistory(
                        user=signer_user,
                        recognized_text="THANK YOU",
                        translated_text="ಧನ್ಯವಾದಗಳು",
                        target_language="Kannada",
                        signs_sequence=["THANK YOU"],
                        avg_confidence=91.8,
                    ),
                    ConversationHistory(
                        user=signer_user,
                        recognized_text="WATER",
                        translated_text="पानी",
                        target_language="Hindi",
                        signs_sequence=["W", "A", "T", "E", "R"],
                        avg_confidence=89.5,
                    ),
                ]
            )

        if PredictionFeedback.objects.count() == 0:
            PredictionFeedback.objects.create(
                user=signer_user,
                predicted_label="P",
                corrected_label="H",
                confidence=66.4,
                sentence_context="HELLO",
                notes="Low-light hand angle caused H to be read as P.",
                status=PredictionFeedback.STATUS_PENDING,
            )

        self.stdout.write(self.style.SUCCESS("Seeded Languages, 50 ISL Vocabulary signs, Demo Users, and Sample Data."))
