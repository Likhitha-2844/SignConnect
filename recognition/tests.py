"""
Comprehensive Django REST API Test Suite for Multilingual ISL System.
"""

from django.contrib.auth import get_user_model
from django.test import TestCase
from rest_framework.test import APIClient

from .models import ConversationHistory, Language, SignVocabulary, UserProfile

User = get_user_model()


class ISLFullStackAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.signer = User.objects.create_user(username="test_signer", password="Password123!")
        UserProfile.objects.create(user=self.signer, role=UserProfile.ROLE_SIGNER, preferred_language="Hindi")

        self.admin = User.objects.create_user(
            username="test_admin", password="Password123!", is_staff=True, is_superuser=True
        )
        UserProfile.objects.create(user=self.admin, role=UserProfile.ROLE_ADMIN, preferred_language="English")

        Language.objects.create(name="English", code="en", native_name="English", speech_locale="en-IN")
        Language.objects.create(name="Hindi", code="hi", native_name="हिन्दी", speech_locale="hi-IN")
        SignVocabulary.objects.create(label="A", category="alphabet", hand_type="two-handed")

    def _login(self, username, password="Password123!"):
        res = self.client.post("/api/auth/login/", {"username": username, "password": password}, format="json")
        self.assertEqual(res.status_code, 200)
        return res.data["access"], res.data["user"]

    def test_register_and_jwt_login(self):
        res = self.client.post(
            "/api/auth/register/",
            {
                "username": "new_listener",
                "password": "Password123!",
                "role": "listener",
                "preferred_language": "Kannada",
                "full_name": "Listener Test",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.data["user"]["role"], "listener")
        self.assertIn("access", res.data)

        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {res.data['access']}")
        me = self.client.get("/api/auth/me/")
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.data["preferred_language"], "Kannada")

    def test_landmark_recognition_with_l_shape_landmarks(self):
        # Construct an 'L' hand landmark payload (thumb & index extended, others curled)
        pts = [{"x": 0.5, "y": 0.8, "z": 0.0} for _ in range(21)]
        pts[3] = {"x": 0.42, "y": 0.78, "z": 0.0}
        pts[4] = {"x": 0.25, "y": 0.76, "z": 0.0}  # thumb tip extended
        pts[6] = {"x": 0.50, "y": 0.62, "z": 0.0}
        pts[8] = {"x": 0.50, "y": 0.35, "z": 0.0}  # index tip extended
        pts[10] = {"x": 0.54, "y": 0.68, "z": 0.0}
        pts[12] = {"x": 0.54, "y": 0.75, "z": 0.0}
        pts[14] = {"x": 0.58, "y": 0.69, "z": 0.0}
        pts[16] = {"x": 0.58, "y": 0.76, "z": 0.0}
        pts[17] = {"x": 0.62, "y": 0.72, "z": 0.0}
        pts[18] = {"x": 0.62, "y": 0.70, "z": 0.0}
        pts[20] = {"x": 0.62, "y": 0.77, "z": 0.0}

        res = self.client.post(
            "/api/recognize/landmarks/",
            {"hands": [{"side": "Right", "points": pts}]},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.data["success"])
        self.assertTrue(res.data["hand_detected"])
        self.assertTrue(res.data["letter"] in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))

    def test_translation_and_conversations_and_feedback(self):
        token, _ = self._login("test_signer")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {token}")

        tr = self.client.get("/api/translate/?text=HELLO&language=Hindi")
        self.assertEqual(tr.status_code, 200)
        self.assertEqual(tr.json()["translation"], "नमस्ते")

        conv = self.client.post(
            "/api/conversations/",
            {
                "recognized_text": "HELLO",
                "target_language": "Hindi",
                "avg_confidence": 94.5,
                "signs_sequence": ["H", "E", "L", "L", "O"],
            },
            format="json",
        )
        self.assertEqual(conv.status_code, 201)
        self.assertEqual(conv.data["translated_text"], "नमस्ते")
        self.assertEqual(ConversationHistory.objects.count(), 1)

        fb = self.client.post(
            "/api/feedback/",
            {
                "predicted_label": "P",
                "corrected_label": "H",
                "confidence": 67.2,
                "sentence_context": "HELLO",
                "notes": "Low light",
            },
            format="json",
        )
        self.assertEqual(fb.status_code, 201)
        fb_id = fb.data["id"]

        self.assertEqual(self.client.get("/api/admin/reports/").status_code, 403)
        self.assertEqual(self.client.patch(f"/api/feedback/{fb_id}/", {"status": "approved"}, format="json").status_code, 403)

        admin_token, _ = self._login("test_admin")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {admin_token}")

        approve = self.client.patch(f"/api/feedback/{fb_id}/", {"status": "approved"}, format="json")
        self.assertEqual(approve.status_code, 200)
        self.assertEqual(approve.data["status"], "approved")

        vocab = self.client.post(
            "/api/vocabulary/",
            {"label": "NAMASTE", "category": "word", "hand_type": "two-handed", "description": "Greeting"},
            format="json",
        )
        self.assertEqual(vocab.status_code, 201)

        rep = self.client.get("/api/admin/reports/")
        self.assertEqual(rep.status_code, 200)
        self.assertGreaterEqual(rep.data["model_evaluation"]["overall_accuracy"], 95.0)

        csv_res = self.client.get("/api/admin/reports/download/?export=csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res["Content-Type"])

    def test_admin_only_dataset_and_training_access(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from recognition import sign_engine, trainer, views

        # 1. Anonymous user rejected
        self.assertIn(self.client.get("/api/admin/dataset/").status_code, (401, 403))
        self.assertIn(self.client.post("/api/admin/dataset/train/", {}, format="json").status_code, (401, 403))

        # 2. Signer (non-admin) rejected with 403
        signer_token, _ = self._login("test_signer")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {signer_token}")
        self.assertEqual(self.client.get("/api/admin/dataset/").status_code, 403)
        self.assertEqual(
            self.client.post(
                "/api/admin/dataset/sample/",
                {"label": "A", "feature_vector": [0.1] * 126},
                format="json",
            ).status_code,
            403,
        )
        self.assertEqual(self.client.post("/api/admin/dataset/train/", {}, format="json").status_code, 403)

        # 3. Admin allowed using isolated temp directory
        admin_token, _ = self._login("test_admin")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {admin_token}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "dataset"
            w_path = tmp_path / "weights.npz"
            cm_path = tmp_path / "cm.csv"
            lbl_path = tmp_path / "labels.txt"
            with patch.object(trainer, "DATASET_DIR", ds_dir), \
                 patch.object(views, "DATASET_DIR", ds_dir), \
                 patch.object(trainer, "WEIGHTS_PATH", w_path), \
                 patch.object(trainer, "CM_PATH", cm_path), \
                 patch.object(trainer, "LABELS_PATH", lbl_path), \
                 patch.object(sign_engine, "WEIGHTS_PATH", str(w_path)), \
                 patch.object(sign_engine, "LABELS_PATH", str(lbl_path)):
                for lbl, val in (("ALPHA", 0.1), ("BETA", 0.9)):
                    for _ in range(4):
                        add_res = self.client.post(
                            "/api/admin/dataset/sample/",
                            {"label": lbl, "feature_vector": [val] * 126},
                            format="json",
                        )
                        self.assertEqual(add_res.status_code, 201)

                sum_res = self.client.get("/api/admin/dataset/")
                self.assertEqual(sum_res.status_code, 200)
                self.assertEqual(sum_res.data["total_samples"], 8)

                train_res = self.client.post("/api/admin/dataset/train/", {"epochs": 30}, format="json")
                self.assertEqual(train_res.status_code, 200)
                self.assertTrue(train_res.data["success"])
                self.assertEqual(train_res.data["backend_mode"], "numpy")
                self.assertEqual(train_res.data["metrics"]["classes_count"], 2)

                del_res = self.client.delete("/api/admin/dataset/BETA/")
                self.assertEqual(del_res.status_code, 204)

        # 4. Single-admin guard: cannot promote another user to admin
        promote_res = self.client.patch(
            f"/api/admin/users/{self.signer.id}/",
            {"role": "admin"},
            format="json",
        )
        self.assertEqual(promote_res.status_code, 400)

        sign_engine.SignRecognitionEngine.get_instance().reload_model()
