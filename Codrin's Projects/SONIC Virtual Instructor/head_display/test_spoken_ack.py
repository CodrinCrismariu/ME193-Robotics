"""Spoken turns publish MQTT only when asked, and never on a topic the tutor invented."""
import unittest

from head_display.live_turn import spoken_ack


class SpokenAck(unittest.TestCase):
    def test_unrequested_ack_is_dropped(self):
        # Seen live: "Can you wave at me and say hi?" -> move + display + mqtt_ack(topic="fred")
        self.assertIsNone(spoken_ack("Can you wave at me and say hi?", {"topic": "fred", "message": "I am done"}, "codrin"))
        self.assertIsNone(spoken_ack("Put hello on the LED matrix.", {"topic": "fred"}, "codrin"))

    def test_requested_ack_uses_own_topic(self):
        # Seen live: "Send I'm done over MQTT." -> mqtt_ack(topic="done")
        ack = spoken_ack("Send I'm done over MQTT.", {"topic": "done", "message": "I am done"}, "codrin")
        self.assertEqual(ack, {"topic": "codrin", "message": "I am done"})

    def test_named_topic_and_message(self):
        ack = spoken_ack('Publish the message "lab ready" to the topic team/check over MQTT', {"topic": "x"}, "codrin")
        self.assertEqual(ack, {"topic": "team/check", "message": "lab ready"})
        ack = spoken_ack("Over M.Q.T.T. on topic test1 say you're finished", {"message": "ok"}, "codrin")
        self.assertEqual(ack, {"topic": "test1", "message": "I am done"})


if __name__ == "__main__":
    unittest.main()
