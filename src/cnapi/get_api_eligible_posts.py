from datetime import datetime
from typing import Dict, List
from urllib.parse import urlencode

from cnapi.xurl_util import run_xurl
from cnapi.sensitivity import skip_sensitive

from data_models import Media, Post, PostWithContext, UnavailableReference


def _fetch_posts_eligible_for_notes(
    max_results: int = 2, test_mode: bool = True, pagination_token: str | None = None,
    *, include_authors: bool = False, include_link_entities: bool = False,
) -> dict:
    """
    Fetch posts eligible for notes by calling the Community Notes API.
    For more details, see: https://docs.x.com/x-api/community-notes/introduction
    Args:
        max_results: Maximum number of results to return (default is 2).
        test_mode: If True, use test mode for the API (default is True).
    Returns:
        A dictionary containing the API response.
    """
    expansions = "attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys"
    if include_authors:
        expansions += ",author_id,referenced_tweets.id.author_id"
    path = (
        "/2/notes/search/posts_eligible_for_notes"
        f"?test_mode={'true' if test_mode else 'false'}"
        f"&max_results={max_results}"
        "&tweet.fields=author_id,created_at,public_metrics,possibly_sensitive,attachments,referenced_tweets,media_metadata,note_tweet,note_request_suggestions,suggested_source_links_with_counts"
        f"{',entities' if include_link_entities else ''}"
        f"&expansions={expansions}"
        "&media.fields=alt_text,duration_ms,height,media_key,preview_image_url,public_metrics,type,url,width,variants"
    )
    if include_authors:
        path += "&user.fields=username,name"
    if pagination_token:
        path += "&" + urlencode({"pagination_token": pagination_token})
    cmd = [
        "xurl",
        path,
    ]
    return run_xurl(cmd)

def _parse_individual_post(item: Dict, media_by_key: Dict[str, Dict], users: Dict[str, Dict]) -> Post:
    media_objs: List[Media] = []
    media_keys = item.get("attachments", {}).get("media_keys", [])

    for key in media_keys:
        if key in media_by_key:
            media_obj = Media(**media_by_key[key])
            media_objs.append(media_obj)

    text = item["text"]
    note_tweet_text = item.get("note_tweet", {}).get("text", "")
    if note_tweet_text:
        text = note_tweet_text

    metrics = item.get("public_metrics")
    impressions = metrics.get("impression_count") if isinstance(metrics, dict) else None
    post = Post(
        post_id=item["id"],
        author_id=item["author_id"],
        author_username=users.get(item["author_id"], {}).get("username"),
        author_name=users.get(item["author_id"], {}).get("name"),
        created_at=datetime.fromisoformat(
            item["created_at"].replace("Z", "+00:00")
        ),
        text=text,
        impression_count=impressions if type(impressions) is int and impressions >= 0 else None,
        media=media_objs,
        attachment_count=len(media_keys),
    )
    return post


def _parse_posts_eligible_response(resp: Dict) -> List[PostWithContext]:
    """
    Convert the raw JSON dict returned by `fetch_posts_eligible_for_notes`
    into a list of `Post` objects with their associated `Media`.

    For more details, see: https://docs.x.com/x-api/community-notes/introduction
    Args:
        resp: The raw response from the API, as a dictionary.
    Returns:
        A list of `Post` objects, each containing associated `Media` objects if available.
    """
    includes_media = resp.get("includes", {}).get("media", [])
    media_by_key = {m["media_key"]: m for m in includes_media}

    includes_posts = resp.get("includes", {}).get("tweets", [])
    posts_by_id = {t["id"]: t for t in includes_posts}
    users = {u["id"]: u for u in (resp.get("includes") or {}).get("users", [])}

    # rename type field to media_type to avoid name conflict with type
    for media_obj in media_by_key.values():
        media_obj["media_type"] = media_obj.pop("type")

    posts: List[Post] = []
    for item in resp.get("data", []):
        if skip_sensitive(item) or any(
            skip_sensitive(posts_by_id.get(ref["id"], {}))
            for ref in item.get("referenced_tweets", [])
        ):
            continue
        post = _parse_individual_post(item, media_by_key, users)

        # What people who requested a note on this post suggested. These are un-vetted user input.
        # The RSI research strategy may use suggestions as search leads.
        note_request_suggestions = item.get("note_request_suggestions", [])  # [{"suggestion_id": str, "suggestion": str}]
        suggested_source_links_with_counts = item.get("suggested_source_links_with_counts", [])  # [{"url": str, "count": str}]

        # Handle quoted and in-reply-to posts ("referenced_tweets")
        quoted_post = None
        in_reply_to_post = None
        unavailable = []
        if 'referenced_tweets' in item:
            for ref in item["referenced_tweets"]:
                referenced_post_id = ref["id"]
                if referenced_post_id not in posts_by_id:
                    if ref["type"] in ("quoted", "replied_to"):
                        unavailable.append(UnavailableReference(relation=ref["type"], post_id=referenced_post_id))
                    continue
                referenced_post_item = posts_by_id[referenced_post_id]
                referenced_post = _parse_individual_post(referenced_post_item, media_by_key, users)

                if ref["type"] == "quoted":
                    assert quoted_post is None, "Multiple quoted posts found in a single post"
                    quoted_post = referenced_post
                elif ref["type"] == "replied_to":
                    assert in_reply_to_post is None, "Multiple in-reply-to posts found in a single post"
                    in_reply_to_post = referenced_post
                else:
                    raise ValueError(f"Unknown referenced tweet type: {ref['type']} (expected 'quoted' or 'replied_to')")

        post_with_context = PostWithContext(
            post=post,
            quoted_post=quoted_post,
            in_reply_to_post=in_reply_to_post,
            unavailable_references=unavailable,
            note_request_suggestions=note_request_suggestions,
            suggested_source_links_with_counts=suggested_source_links_with_counts,
        )
        posts.append(post_with_context)

    return posts


def get_posts_eligible_for_notes(
    max_results: int = 2, test_mode: bool = True
) -> List[PostWithContext]:
    """
    Get posts eligible for notes by calling the Community Notes API.
    For more details, see: https://docs.x.com/x-api/community-notes/introduction

    Returns:
        A list of `Post` objects.
    """
    posts, _ = get_eligible_page(max_results, test_mode=test_mode)
    return posts


def get_eligible_page(
    max_results: int, pagination_token: str | None = None, *, include_authors: bool = False, include_link_entities: bool = False, test_mode: bool = True,
) -> tuple[list[PostWithContext], str | None]:
    response = _fetch_posts_eligible_for_notes(
        max_results=max_results, test_mode=test_mode, pagination_token=pagination_token, include_authors=include_authors, include_link_entities=include_link_entities
    )
    if not test_mode and not response.get("data"):
        empty_page = response.get("data") == [] or (response.get("meta") or {}).get("result_count") == 0
        if not empty_page or response.get("errors"):
            raise ValueError("Public feed returned no identifiable result")
    posts = _parse_posts_eligible_response(response)
    if include_link_entities:
        from authored_links import expanded_case, link_destinations

        by_post = link_destinations(response)
        posts = [case[0] if (case := expanded_case(post, by_post)) else post for post in posts]
    if not test_mode:
        posts = [post for post in posts if not post.has_media_attachments]
    return posts, (response.get("meta") or {}).get("next_token")


def get_original_for_review(post_id: str, *, include_link_entities: bool = False) -> PostWithContext | None:
    """Read the full current original with its attached media and quoted/replied-to context."""
    query = urlencode({
        "ids": post_id,
        "tweet.fields": "author_id,created_at,attachments,possibly_sensitive,referenced_tweets,note_tweet"
                        + (",entities" if include_link_entities else ""),
        "expansions": "attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys",
        "media.fields": "height,media_key,preview_image_url,type,url,width",
    })
    raw = run_xurl(["xurl", "/2/tweets?" + query], verbose_if_failed=False)
    post = next((post for post in _parse_posts_eligible_response(raw) if post.post.post_id == post_id), None)
    if post and include_link_entities:
        from authored_links import expanded_case, link_destinations

        if case := expanded_case(post, link_destinations(raw)):
            return case[0]
    return post


def get_public_page(max_results: int, pagination_token: str | None = None) -> tuple[list[PostWithContext], str | None]:
    return get_eligible_page(max_results, pagination_token, test_mode=False)
