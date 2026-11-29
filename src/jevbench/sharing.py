"""Acceptance gates for the cross-request-only experimental contract."""


def common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def validate_sharing_identity(identity):
    if identity.get("demo_only") or not (identity.get("prefix_sharing") or identity.get("cross_request_prefix_reuse")):
        return
    if (identity.get("sharing_scope") != "cross_request_only"
            or identity.get("prefix_sharing") is not True
            or identity.get("within_request_prefix_reuse") is not False
            or identity.get("cross_request_prefix_reuse") is not True
            or identity.get("cache_semantics_version") != 3):
        raise ValueError("Prefix sharing requires cross_request_only semantics version 3; historical runs are ineligible")


def validate_sharing_trace(rows, replay, identity):
    """Check every path's source against the previous completed request/episode.

    This checks saved execution diagnostics; forward-level tests independently
    check that implementations execute exactly the claimed unmatched tokens.
    """
    validate_sharing_identity(identity)
    if identity.get("demo_only") or not identity.get("prefix_sharing"):
        return
    diagnostics = replay.get("execution_diagnostics", {})
    reads = diagnostics.get("reads", [])
    if diagnostics.get("sharing_scope") != "cross_request_only" or len(reads) != len(rows):
        raise ValueError("Missing cross-request path provenance")
    if diagnostics.get("cache_tokens") != identity["cache_tokens"]:
        raise ValueError("Cache budget mismatch in execution diagnostics")
    previous, episode, sequence = None, None, 0
    for row, read in zip(rows, reads):
        current_episode = row.get("metadata", {}).get("episode_id")
        if current_episode != episode:
            previous, sequence = None, 0
            episode = current_episode
        if read.get("request_id") != row["id"] or read.get("request_sequence") != sequence:
            raise ValueError("Request cache provenance is out of order")
        expected = {(s["id"], q["id"], i) for s in row["states"] for q in s["questions"]
                    for i in range(1 if q["kind"] == "boolean" else len(q["candidates"]))}
        paths = read.get("paths", [])
        actual = {(p.get("state_id"), p.get("question_id"), p.get("path_index")) for p in paths}
        if len(paths) != len(expected) or actual != expected:
            raise ValueError("Missing or duplicate path provenance")
        for path in paths:
            length, reused, computed, eligible = (path.get(k) for k in
                ("path_tokens", "reused_tokens", "computed_tokens", "eligible_tokens"))
            if (any(type(n) is not int for n in (length, reused, computed, eligible))
                    or not 0 <= reused <= eligible < length or computed != length - reused):
                raise ValueError("Invalid prefix execution token counts")
            source = path.get("source_request_id")
            source_sequence = path.get("source_request_sequence")
            if reused:
                if previous is None or source != previous or source == row["id"] or source_sequence != sequence - 1:
                    raise ValueError("Within-request or nonhistorical prefix reuse detected")
            elif source is not None or source_sequence is not None:
                raise ValueError("Cold path must not name a cache source")
        for name in ("reused_tokens", "computed_tokens"):
            if read.get(name) != sum(p[name] for p in paths):
                raise ValueError("Path and request token counts disagree")
        retained = read.get("retained_tokens")
        if type(retained) is not int or not 0 <= retained <= identity["cache_tokens"]:
            raise ValueError("Retained cache exceeds total token-slot budget")
        previous, sequence = row["id"], sequence + 1
