


def switch(items, durations, forecast, known, live):
    best = next((edge for edge in items if edge & live == edge),0)
    promise = 0 if forecast & (known & ~live) else durations[forecast]
    gain = durations[best]-promise
    return (best,gain) if gain>0 else (forecast,0)
