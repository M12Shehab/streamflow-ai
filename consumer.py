from confluent_kafka import Consumer

# Create a Kafka consumer instance
consumer_config = {
    'bootstrap.servers': 'localhost:9092',  # Kafka broker address
    'group.id': 'order-consumers',          # Consumer group ID
    'auto.offset.reset': 'earliest'         # Start consuming from the earliest message
}

consumer = Consumer(consumer_config)

# Subscribe to the Kafka topic
topic_name = 'orders'
consumer.subscribe([topic_name])

# Continuously poll for new messages
try:
    print('Consumer is listening for messages...')
    while True:
        msg = consumer.poll(1.0)  # Poll for messages with a timeout of 1 second
        if msg is None:
            continue  # No message received, continue polling
        if msg.error():
            print(f'Error: {msg.error()}')
            continue
        
        # Process the received message
        print(f'Received message: {msg.value().decode("utf-8")}')
except KeyboardInterrupt:
    print('Consumer interrupted by user')
finally:
    consumer.close()  # Close the consumer to clean up resources