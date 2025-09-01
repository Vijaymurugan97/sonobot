def truncate_middle(s: str, max_len: int = 120):
    """Truncate string in the middle with ellipsis if too long."""
    if len(s) <= max_len: 
        return s
    keep = max_len // 2
    return s[:keep] + ' … ' + s[-keep:]
