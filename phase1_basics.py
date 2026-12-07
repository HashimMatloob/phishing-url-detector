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


if __name__ == '__main__':
    sample_url = 'http://secure-login.paypal.verify-account.xyz/update?id=48291'
    print('URL:', sample_url)
    print('Length:', get_url_length(sample_url))
    print('Dots:', count_dots(sample_url))
    print('Has @:', has_at_symbol(sample_url))
    print('Hyphens:', count_hyphens(sample_url))
    print('Uses HTTPS:', uses_https(sample_url))
    print('Digits:', count_digits(sample_url))
