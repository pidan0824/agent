"""Compare available category facts without treating missing labels as matches."""


def _known(value):
    return value is not None and str(value).strip().casefold() not in ('', '0', 'unknown', '其他', '其他/other')


def category_relation(left, right):
    """Use the deepest shared category; None means insufficient category facts."""
    for level in (3, 2):
        for suffix in ('id', 'name'):
            key = f'category_level{level}_{suffix}'
            if _known(left.get(key)) and _known(right.get(key)):
                return left[key] == right[key]
    return None


def usable_reference(product, targets):
    """Only discard references known to be outside every target category."""
    return any(category_relation(product, target) is not False for target in targets)
