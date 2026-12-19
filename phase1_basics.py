from urllib.parse import urlparse

# url = 'http://secure-login.paypal.verify-account.xyz/update?id=48291'
# print(len(url))
# print(url.count('.'))
# print('@' in url)
def get_url_length(url):
    """Return total character length of the URL."""
    return len(url)


def count_dots(url):
    """Return total number of '.' characters in the URL."""        
    return url.count('.')


def has_at_symbol(url):
    """Return 1 if '@' is present in the URL, otherwise 0."""
    if '@' in url:
        return 1
    return 0


def count_hyphens(url):
    """Return total number of '-' characters in the URL."""
    return url.count('-')


def uses_https(url):
    """Return 1 if the URL starts with 'https://', otherwise 0."""
    if url.lower().startswith('https://'):
        return 1
    return 0


def count_digits(url):
    """Count numeric digit characters (0-9) in the URL."""
    digits = 0
    for ch in url:
        if ch.isdigit():
            digits += 1
    return digits


def extract_basic_features(url):
    """Return a dictionary of the 6 starter features for a URL."""
    return {
        'url_length': get_url_length(url),
        'dot_count': count_dots(url),
        'has_at': has_at_symbol(url),
        'hyphen_count': count_hyphens(url),
        'uses_https': uses_https(url),
        'digit_count': count_digits(url),
    }


def parse_url_parts(url):
    """Return the hostname and path extracted from the URL."""
    parsed = urlparse(url)
    return parsed.hostname, parsed.path


if __name__ == '__main__':
    sample_urls = [
        # 5 normal-looking URLs
        'https://www.google.com',
        'https://github.com/login',
        'https://www.wikipedia.org/wiki/Python',
        'https://www.dawn.com/news',
        'https://docs.python.org/3/library/urllib.parse.html',
        # 5 suspicious-looking URLs
        'http://secure-login.paypal.verify-account.xyz/update?id=48291',
        'http://192.168.1.45/bank-login/verify.php',
        'http://google.com@evil-phish-site.ru/signin',
        'http://account-security-alert.tk/confirm?user=994812',
        'https://amazon-support-ticket-8821.info/billing/update',
    ]

    for url in sample_urls:
        features = extract_basic_features(url)
        hostname, path = parse_url_parts(url)
        print(url)
        print(' -> hostname:', hostname, '| path:', path)
        print(' -> features:', features)
