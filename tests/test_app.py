import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("streamlit"), "Streamlit 실행 환경 선택 검사")
class AppTestCase(unittest.TestCase):
    def test_dashboard(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
            default_timeout=15,
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("download_button")), 2)
        self.assertTrue(app.info)
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.info)
        app.sidebar.selectbox[0].select("SOUTH").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.selectbox[0].value, "SOUTH")
        app.sidebar.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.selectbox[0].value, "NORTH")
