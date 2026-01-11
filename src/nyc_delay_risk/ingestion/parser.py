import logging
from google.protobuf.json_format import MessageToDict
from google.transit import gtfs_realtime_pb2
from ..utils.time import utc_now, from_epoch_seconds

logger = logging.getLogger(__name__)


def parse_feed(feed_bytes, url=None, route_filter=None):
    """Parse GTFS-RT protobuf feed and extract entities.
    
    Args:
        feed_bytes: Raw protobuf bytes from feed
        url: Optional URL for error logging
        route_filter: Optional set[str] of route IDs to filter by. If provided and non-empty,
                     only entities with route_id in this set will be included.
        
    Returns:
        tuple: (feed_timestamp, list of parsed entity dicts)
        
    Raises:
        ValueError: If protobuf parsing fails (with "protobuf_parse_error" message)
    """
    feed_message = gtfs_realtime_pb2.FeedMessage()
    try:
        feed_message.ParseFromString(feed_bytes)
    except Exception as e:
        # Log detailed error information
        feed_len = len(feed_bytes) if feed_bytes else 0
        first_bytes = repr(feed_bytes[:32]) if feed_bytes and len(feed_bytes) >= 32 else repr(feed_bytes)
        url_str = url if url else "unknown"
        
        logger.warning(
            f"Error parsing protobuf feed from {url_str}: {e}. "
            f"Feed length: {feed_len}, First 32 bytes: {first_bytes}"
        )
        raise ValueError("protobuf_parse_error") from e
    
    # Get feed timestamp from header, or use current time
    feed_ts = from_epoch_seconds(feed_message.header.timestamp if feed_message.header.timestamp else None)
    
    parsed_entities = []
    
    for entity in feed_message.entity:
        route_id = None  # Extract route_id for filtering
        
        # Detect entity type
        if entity.HasField("alert"):
            feed_type = "service_alerts"
            alert = entity.alert
            line_id = None
            stop_id = None
            trip_id = None
            
            # Extract route_id from informed_entity (take first non-empty)
            if alert.informed_entity and len(alert.informed_entity) > 0:
                for informed_entity in alert.informed_entity:
                    if informed_entity.HasField("route_id"):
                        route_id = informed_entity.route_id
                        if not line_id:
                            line_id = route_id
                        break
                if alert.informed_entity[0].HasField("stop_id"):
                    stop_id = alert.informed_entity[0].stop_id
            
        elif entity.HasField("trip_update"):
            feed_type = "trip_updates"
            trip_update = entity.trip_update
            line_id = None
            stop_id = None
            trip_id = None
            
            # Extract from trip
            if trip_update.HasField("trip"):
                if trip_update.trip.HasField("route_id"):
                    route_id = trip_update.trip.route_id
                    line_id = route_id
                if trip_update.trip.HasField("trip_id"):
                    trip_id = trip_update.trip.trip_id
            
            # Extract stop_id from stop_time_update[0] if present
            if trip_update.stop_time_update and len(trip_update.stop_time_update) > 0:
                if trip_update.stop_time_update[0].HasField("stop_id"):
                    stop_id = trip_update.stop_time_update[0].stop_id
                    
        elif entity.HasField("vehicle"):
            feed_type = "vehicle_positions"
            vehicle = entity.vehicle
            line_id = None
            stop_id = None
            trip_id = None
            
            # Extract from trip
            if vehicle.HasField("trip"):
                if vehicle.trip.HasField("route_id"):
                    route_id = vehicle.trip.route_id
                    line_id = route_id
                if vehicle.trip.HasField("trip_id"):
                    trip_id = vehicle.trip.trip_id
            
            # Extract stop_id if present
            # Note: current_stop_id may not exist in all protobuf versions
            # Wrap in try-except to handle gracefully
            try:
                if vehicle.current_stop_id:
                    stop_id = vehicle.current_stop_id
            except AttributeError:
                # Field doesn't exist in this protobuf version, skip
                stop_id = None
        else:
            # Skip unknown entity types
            continue
        
        # Apply route filtering if enabled
        if route_filter and len(route_filter) > 0:
            # Uppercase route_id for comparison (routes in filter are already uppercased)
            route_id_upper = route_id.upper() if route_id else None
            if not route_id_upper or route_id_upper not in route_filter:
                # Skip this entity
                continue
        
        # Get entity_id if present
        entity_id = entity.id if entity.id else None
        
        # Convert entity to dict for payload
        payload = MessageToDict(entity, preserving_proto_field_name=True)
        
        parsed_entities.append({
            "feed_type": feed_type,
            "entity_id": entity_id,
            "event_ts": feed_ts,
            "line_id": line_id,  # Keep "line_id" key for DB compatibility
            "stop_id": stop_id,
            "trip_id": trip_id,
            "payload": payload
        })
    
    return feed_ts, parsed_entities

