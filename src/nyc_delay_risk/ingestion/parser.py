import logging
from google.protobuf.json_format import MessageToDict
from google.transit import gtfs_realtime_pb2
from ..utils.time import utc_now, from_epoch_seconds

logger = logging.getLogger(__name__)


def parse_feed(feed_bytes):
    """Parse GTFS-RT protobuf feed and extract entities.
    
    Returns:
        tuple: (feed_timestamp, list of parsed entity dicts)
    """
    feed_message = gtfs_realtime_pb2.FeedMessage()
    feed_message.ParseFromString(feed_bytes)
    
    # Get feed timestamp from header, or use current time
    feed_ts = from_epoch_seconds(feed_message.header.timestamp if feed_message.header.timestamp else None)
    
    parsed_entities = []
    
    for entity in feed_message.entity:
        # Detect entity type
        if entity.HasField("alert"):
            feed_type = "service_alerts"
            alert = entity.alert
            line_id = None
            stop_id = None
            trip_id = None
            
            # Extract line_id from informed_entity[0].route_id if present
            if alert.informed_entity and len(alert.informed_entity) > 0:
                if alert.informed_entity[0].HasField("route_id"):
                    line_id = alert.informed_entity[0].route_id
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
                    line_id = trip_update.trip.route_id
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
                    line_id = vehicle.trip.route_id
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
        
        # Get entity_id if present
        entity_id = entity.id if entity.id else None
        
        # Convert entity to dict for payload
        payload = MessageToDict(entity, preserving_proto_field_name=True)
        
        parsed_entities.append({
            "feed_type": feed_type,
            "entity_id": entity_id,
            "event_ts": feed_ts,
            "line_id": line_id,
            "stop_id": stop_id,
            "trip_id": trip_id,
            "payload": payload
        })
    
    return feed_ts, parsed_entities

