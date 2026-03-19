import requests
from geopy.distance import geodesic

def fetch_nearby_hospitals(user_lat: float, user_lon: float, radius_meters: int = 5000):
    """
    Queries the free OpenStreetMap Overpass API for nearby healthcare facilities.
    """
    print(f"🏥 Searching OpenStreetMap for hospitals within {radius_meters}m...")
    
    overpass_url = "http://overpass-api.de/api/interpreter"
    overpass_query = f"""
    [out:json];
    (
      node["amenity"="hospital"](around:{radius_meters},{user_lat},{user_lon});
      node["amenity"="clinic"](around:{radius_meters},{user_lat},{user_lon});
    );
    out body;
    """
    
    try:
        response = requests.post(overpass_url, data={'data': overpass_query}, timeout=10)
        data = response.json()
    except Exception as e:
        print(f"❌ Overpass API failed: {e}")
        return []

    hospitals = []
    user_coords = (user_lat, user_lon)

    for element in data.get('elements', []):
        if 'tags' in element and 'name' in element['tags']:
            h_lat = element['lat']
            h_lon = element['lon']
            dist_km = geodesic(user_coords, (h_lat, h_lon)).kilometers
            
            hospitals.append({
                "name": element['tags']['name'],
                "distance_km": round(dist_km, 2),
                # Format a clean, clickable Google Maps URL using the coordinates
                "google_maps_link": f"https://www.google.com/maps/search/?api=1&query={h_lat},{h_lon}"
            })

    # Sort by closest distance and return top 3
    sorted_hospitals = sorted(hospitals, key=lambda x: x['distance_km'])
    return sorted_hospitals[:3]
