/* SPDX-License-Identifier: Apache-2.0 */
/* Out-of-tree pure C11 consumer check against installed LocalTune prefix. */
#include <localtune/localtune.h>

#include <stdio.h>
#include <string.h>

_Static_assert(LOCALTUNE_ABI_VERSION == 1u, "Unexpected LocalTune ABI version");

static int check(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "ConsumerC11 FAIL: %s\n", msg);
        return 0;
    }
    return 1;
}

int main(void) {
    lt_session_config cfg = lt_session_default_config();
    lt_session_config bad_cfg = cfg;
    lt_session *session = NULL;
    lt_session_state state = LT_STATE_NEW;
    lt_capabilities caps;
    lt_event ev;
    bool has_event = false;
    uint64_t overflow = 0;
    char short_buf[5] = {'z', 'z', 'z', 'z', 'z'};
    size_t needed = 0;
    const char *err = NULL;

    if (!check(lt_abi_version() == LOCALTUNE_ABI_VERSION, "ABI mismatch") ||
        !check(lt_version_string()[0] != '\0', "empty version string") ||
        !check(lt_exit_code_for_status(LT_STATUS_OK) == 0, "exit OK != 0") ||
        !check(lt_exit_code_for_status(LT_STATUS_UNSUPPORTED) == 3, "exit UNSUPPORTED != 3") ||
        !check(lt_exit_code_for_status(LT_STATUS_BUDGET_REFUSED) == 4, "exit BUDGET != 4") ||
        !check(lt_exit_code_for_status(LT_STATUS_CANCELLED) == 7, "exit CANCELLED != 7") ||
        !check(lt_exit_code_for_status(LT_STATUS_VERSION_MISMATCH) == 8, "exit VERSION != 8")) {
        return 1;
    }

    memset(&caps, 0, sizeof(caps));
    caps.struct_size = (uint32_t)sizeof(caps);
    caps.abi_version = LOCALTUNE_ABI_VERSION;
    if (!check(lt_get_capabilities(&caps) == LT_STATUS_OK, "get_capabilities failed") ||
        !check(caps.has_inspect == true, "inspect must be enabled")) {
        return 1;
    }

    /* Version mismatch must be rejected cleanly. */
    bad_cfg.abi_version = 999u;
    if (!check(lt_session_create(&bad_cfg, &session) == LT_STATUS_VERSION_MISMATCH,
               "bad abi_version was accepted") ||
        !check(session == NULL, "failed create populated handle")) {
        return 1;
    }

    err = lt_last_error();
    if (!check(err != NULL && err[0] != '\0', "missing error string")) {
        return 1;
    }
    needed = lt_get_last_error(NULL, 0);
    if (!check(needed == strlen(err), "error size query mismatch") ||
        !check(lt_get_last_error(short_buf, sizeof(short_buf)) == needed,
               "short buffer returned wrong needed size") ||
        !check(short_buf[sizeof(short_buf) - 1] == '\0', "short buffer not NUL-terminated")) {
        return 1;
    }

    /* NULL handles fail cleanly. */
    if (!check(lt_session_get_state(NULL, &state) == LT_STATUS_INVALID_ARGUMENT,
               "NULL session get_state accepted")) {
        return 1;
    }

    if (!check(lt_session_create(&cfg, &session) == LT_STATUS_OK && session != NULL,
               "session create failed")) {
        return 1;
    }
    if (!check(lt_session_get_state(session, &state) == LT_STATUS_OK && state == LT_STATE_NEW,
               "initial state != NEW")) {
        return 1;
    }
    if (!check(lt_session_cancel(session) == LT_STATUS_OK, "cancel failed") ||
        !check(lt_session_is_cancelled(session) == true, "cancel flag not set") ||
        !check(lt_session_get_state(session, &state) == LT_STATUS_OK && state == LT_STATE_CANCELLED,
               "cancelled state mismatch")) {
        return 1;
    }

    memset(&ev, 0, sizeof(ev));
    ev.struct_size = (uint32_t)sizeof(ev);
    ev.abi_version = LOCALTUNE_ABI_VERSION;
    if (!check(lt_session_poll_event(session, &ev, &has_event) == LT_STATUS_OK && has_event,
               "missing terminal cancel event")) {
        return 1;
    }
    if (!check(lt_session_overflow_count(session, &overflow) == LT_STATUS_OK && overflow == 0,
               "unexpected overflow")) {
        return 1;
    }

    lt_session_destroy(session);
    lt_session_destroy(NULL);
    lt_model_free(NULL);
    lt_tokenizer_free(NULL);
    printf("PASS: ConsumerC11\n");
    return 0;
}
