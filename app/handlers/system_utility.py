
from datetime import datetime


class SystemUtility:
    """Handles system date and time queries."""

    @staticmethod
    def get_current_datetime() -> datetime:
        """Return current local date and time."""
        return datetime.now().astimezone()

    def process(self, query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip().lower()

        if not query:
            return "Please provide a date or time query."

        now = self.get_current_datetime()

        # Combined date and time
        if "date and time" in query or "time and date" in query:
            return (
                f"Today is {now.strftime('%A, %d %B %Y')}. "
                f"The current time is {now.strftime('%I:%M:%S %p')}."
            )

        # Weekday
        if any(term in query for term in [
            "what day",
            "which day",
            "current day",
            "day today",
        ]):
            return f"Today is {now.strftime('%A')}."

        # Date
        if any(term in query for term in [
            "date",
            "today",
        ]):
            return f"Today's date is {now.strftime('%d %B %Y')}."

        # Time
        if any(term in query for term in [
            "time",
            "clock",
        ]):
            return f"The current time is {now.strftime('%I:%M:%S %p')}."

        return "I can help with the current time, date, and day."