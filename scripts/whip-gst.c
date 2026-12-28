/* The WebRTC half of whip-gst.py: GStreamer's webrtcbin as the one that is called.
 *
 *   whip-gst OFFER ANSWER OUT.mkv
 *
 * Reads the offer from a file, writes the answer to another, and what arrives (H.264 and
 * Opus) to a third until its standard input ends.
 *
 *   cc -o whip-gst whip-gst.c $(pkg-config --cflags --libs gstreamer-webrtc-1.0 gstreamer-sdp-1.0)
 *
 * (In C because the Python bindings crash with session descriptions.) */
#define GST_USE_UNSTABLE_API
#include <gst/gst.h>
#include <gst/sdp/sdp.h>
#include <gst/webrtc/webrtc.h>
#include <string.h>

static GstElement *pipe_, *peer, *mux;
static GMainLoop *loop;
static const char *answer_path;

static void on_pad(GstElement *w, GstPad *pad, gpointer x) {
  if (GST_PAD_DIRECTION(pad) != GST_PAD_SRC) return;
  GstCaps *caps = gst_pad_get_current_caps(pad);
  const char *name = gst_structure_get_string(gst_caps_get_structure(caps, 0), "encoding-name");
  gboolean video = g_strcmp0(name, "H264") == 0;
  GstElement *b = gst_parse_bin_from_description(
      video ? "queue ! rtph264depay ! h264parse" : "queue ! rtpopusdepay ! opusparse", TRUE, NULL);
  gst_bin_add(GST_BIN(pipe_), b);
  gst_element_link(b, mux);
  gst_element_sync_state_with_parent(b);
  GstPad *sink = gst_element_get_static_pad(b, "sink");
  g_print("pad %s: %d\n", name, gst_pad_link(pad, sink));
  gst_object_unref(sink);
  gst_caps_unref(caps);
}

static void on_gathering(GstElement *w, GParamSpec *p, gpointer x) {
  GstWebRTCICEGatheringState s;
  g_object_get(peer, "ice-gathering-state", &s, NULL);
  if (s != GST_WEBRTC_ICE_GATHERING_STATE_COMPLETE) return;
  GstWebRTCSessionDescription *d = NULL;
  g_object_get(peer, "local-description", &d, NULL);
  if (!d) return;
  char *text = gst_sdp_message_as_text(d->sdp);
  g_print("%s\n", text);
  g_file_set_contents(answer_path, text, -1, NULL); /* (appears whole) */
  g_free(text);
  gst_webrtc_session_description_free(d);
}

static void on_state(GstElement *w, GParamSpec *p, gpointer x) {
  GstWebRTCPeerConnectionState s;
  g_object_get(peer, "connection-state", &s, NULL);
  g_print("connection state %d\n", s);
}

static void on_answer(GstPromise *promise, gpointer x) {
  GstWebRTCSessionDescription *a = NULL;
  gst_structure_get(gst_promise_get_reply(promise), "answer", GST_TYPE_WEBRTC_SESSION_DESCRIPTION, &a, NULL);
  if (!a) g_error("no answer");
  g_signal_emit_by_name(peer, "set-local-description", a, NULL);
  gst_webrtc_session_description_free(a);
  gst_promise_unref(promise);
}

static void on_offer(GstPromise *promise, gpointer x) {
  gst_promise_unref(promise);
  g_signal_emit_by_name(peer, "create-answer", NULL, gst_promise_new_with_change_func(on_answer, NULL, NULL));
}

static gboolean on_message(GstBus *bus, GstMessage *m, gpointer x) {
  if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_ERROR) {
    GError *e = NULL;
    char *more = NULL;
    gst_message_parse_error(m, &e, &more);
    g_print("error: %s: %s\n", e->message, more);
    g_main_loop_quit(loop);
  }
  if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_EOS) g_main_loop_quit(loop);
  return TRUE;
}

static gboolean quit(gpointer x) {
  g_main_loop_quit(loop);
  return FALSE;
}

static gboolean end(gpointer x) {
  /* the muxer writes what it has */
  GstIterator *it = gst_element_iterate_sink_pads(mux);
  GValue v = G_VALUE_INIT;
  while (gst_iterator_next(it, &v) == GST_ITERATOR_OK) {
    gst_pad_send_event(g_value_get_object(&v), gst_event_new_eos());
    g_value_reset(&v);
  }
  g_timeout_add(2000, quit, NULL);
  return FALSE;
}

static gboolean on_stdin(GIOChannel *c, GIOCondition cond, gpointer x) {
  /* what is in the jitter buffer comes first */
  g_timeout_add(500, end, NULL);
  return FALSE;
}

int main(int argc, char **argv) {
  gst_init(&argc, &argv);
  if (argc != 4) return 2;
  answer_path = argv[2];
  char *text;
  if (!g_file_get_contents(argv[1], &text, NULL, NULL)) return 2;
  loop = g_main_loop_new(NULL, FALSE);
  char *line = g_strdup_printf("webrtcbin name=w bundle-policy=max-bundle latency=200 matroskamux name=m ! filesink location=%s", argv[3]);
  pipe_ = gst_parse_launch(line, NULL);
  peer = gst_bin_get_by_name(GST_BIN(pipe_), "w");
  mux = gst_bin_get_by_name(GST_BIN(pipe_), "m");
  g_signal_connect(peer, "pad-added", G_CALLBACK(on_pad), NULL);
  g_signal_connect(peer, "notify::ice-gathering-state", G_CALLBACK(on_gathering), NULL);
  g_signal_connect(peer, "notify::connection-state", G_CALLBACK(on_state), NULL);
  gst_bus_add_watch(gst_element_get_bus(pipe_), on_message, NULL);
  gst_element_set_state(pipe_, GST_STATE_PLAYING);

  GstSDPMessage *sdp;
  gst_sdp_message_new(&sdp);
  if (gst_sdp_message_parse_buffer((guint8 *)text, strlen(text), sdp) != GST_SDP_OK) return 2;
  GstWebRTCSessionDescription *offer = gst_webrtc_session_description_new(GST_WEBRTC_SDP_TYPE_OFFER, sdp);
  g_signal_emit_by_name(peer, "set-remote-description", offer, gst_promise_new_with_change_func(on_offer, NULL, NULL));
  g_io_add_watch(g_io_channel_unix_new(0), G_IO_IN | G_IO_HUP, on_stdin, NULL);
  g_main_loop_run(loop);
  gst_element_set_state(pipe_, GST_STATE_NULL);
  return 0;
}
