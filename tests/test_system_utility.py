
import unittest

from app.handlers.system_utility import SystemUtility


class TestSystemUtility(unittest.TestCase):

    def setUp(self):
        self.utility = SystemUtility()

    def test_time_query(self):
        result = self.utility.process("time")
        self.assertIn("current time is", result)

    def test_what_is_the_time(self):
        result = self.utility.process("what is the time")
        self.assertIn("current time is", result)

    def test_date_query(self):
        result = self.utility.process("date")
        self.assertIn("Today's date is", result)

    def test_today_query(self):
        result = self.utility.process("today")
        self.assertIn("Today's date is", result)

    def test_day_query(self):
        result = self.utility.process("what day is it")
        self.assertIn("Today is", result)

    def test_empty_query(self):
        result = self.utility.process("")
        self.assertIn("Please provide", result)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.utility.process(123)


if __name__ == "__main__":
    unittest.main()
