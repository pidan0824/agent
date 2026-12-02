"""Observed same-shop quote changes, computed once per shop and cutoff."""

from collections import defaultdict
from agent_simulation.data.common import rows
from agent_simulation.data.market.quotes import business_relation, RECENT_MARKET_SPAN


def shop_activity(data, seller, cutoff, item_ids):
    def read_pairs():
        return rows(data.connection, f"""
            SELECT item_id,time_index,price_raw FROM (
                SELECT item_id,time_index,price_raw,
                       row_number() OVER(PARTITION BY item_id ORDER BY time_index DESC) rn
                FROM {business_relation(data, 'seller')}
                WHERE seller_id=? AND time_index<? AND price_status='observed'
                  AND isfinite(price_raw) AND price_raw>0
            ) WHERE rn<=2 ORDER BY item_id,time_index
        """, [seller, cutoff])
    groups = defaultdict(list)
    for row in data.decision_cached(('shop_quote_pairs', seller, cutoff), read_pairs):
        groups[row['item_id']].append(row)
    start = max(0, cutoff - RECENT_MARKET_SPAN)
    eligible = {item: pair for item, pair in groups.items() if pair[-1]['time_index'] >= start}
    result = {}
    for item in item_ids:
        peers = [pair for peer, pair in eligible.items() if peer != item]
        pairs = [pair for pair in peers if len(pair) == 2]
        result[item] = {
            'source': 'observed', 'excluded_item_id': item,
            'window': {'start_inclusive': start, 'end_exclusive': cutoff},
            'denominator_known_previous_quote': len(pairs),
            'missing_previous_quote_products': len(peers) - len(pairs),
            'up_products': sum(b['price_raw'] > a['price_raw'] for a, b in pairs),
            'down_products': sum(b['price_raw'] < a['price_raw'] for a, b in pairs),
            'earliest_previous_time_index': min((a['time_index'] for a, _ in pairs), default=None),
            'scope': 'All historically observed other products in this shop; latest valid quote ends in window. Previous quote may predate window. Not a causal instruction.',
        }
    return result
