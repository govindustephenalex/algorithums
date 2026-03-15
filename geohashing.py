# Base32 encoding mapping for Geohashing
__base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
__decodemap = {c: i for i, c in enumerate(__base32)}

def geohash_encode(lat, lon, precision=12):
    """
    Encodes latitude and longitude into a geohash string.
    Useful for geospatial indexing and fast searches in a mapping application.
    """
    lat_interval = (-90.0, 90.0)
    lon_interval = (-180.0, 180.0)
    
    geohash = []
    bits = [16, 8, 4, 2, 1]
    bit = 0
    ch = 0
    even = True
    
    while len(geohash) < precision:
        if even:
            mid = (lon_interval[0] + lon_interval[1]) / 2
            if lon > mid:
                ch |= bits[bit]
                lon_interval = (mid, lon_interval[1])
            else:
                lon_interval = (lon_interval[0], mid)
        else:
            mid = (lat_interval[0] + lat_interval[1]) / 2
            if lat > mid:
                ch |= bits[bit]
                lat_interval = (mid, lat_interval[1])
            else:
                lat_interval = (lat_interval[0], mid)
                
        even = not even
        
        if bit < 4:
            bit += 1
        else:
            geohash.append(__base32[ch])
            bit = 0
            ch = 0
            
    return ''.join(geohash)

if __name__ == "__main__":
    lat, lon = 37.7749, -122.4194 # San Francisco
    g_hash = geohash_encode(lat, lon, precision=8)
    print(f"Coordinates ({lat}, {lon}) correspond to Geohash: {g_hash}")
