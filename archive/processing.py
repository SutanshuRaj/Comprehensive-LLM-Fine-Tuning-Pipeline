import os
import json
import re

def process_directory(directory_path):
    conversations = []
    
    # Traverse directory
    for filename in os.listdir(directory_path):
        if filename.endswith('.json'):
            file_path = os.path.join(directory_path, filename)
            conversations.extend(process_file(file_path))
    
    return conversations
def clean(message):
    return re.sub("<.*?>", "", message)

def process_file(file_path):
    conversations = []
    
    # Read JSON file
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            posts = json.load(f)
            if isinstance(posts, list):
                for post in posts:
                    conv = extract_conversation(post)
                    if conv:
                        conversations.extend(conv)
    except json.JSONDecodeError:
        print(f"Failed to parse JSON in {file_path}")
        return []
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return []
    
    return conversations

def extract_conversation(post):
    # Check if post has comments
    if 'comments' not in post or not post['comments']:
        return None
    conversation = []
    # Find accepted answer (post with 'isAnswer' marked as 'Accepted')
    accepted_answer = None
    assistant = None
    for comment in post['comments']:
        if comment.get('isAnswer').lower() == 'accepted answer':
            accepted_answer = comment
            assistant = comment['userName']
            break
    
    # Compile user and assistant messages
    messages = []
    # Process comments chronologically
    current_speaker = "user"
    current_messages = []

    # Add initial post content
    # Remove HTML tags and clean up the content
    initial_content = post.get('post_description', '').replace('<h1 data-id="summary">Summary</h1>', '')
    initial_content = initial_content.replace('<h1 data-id="content">Content</h1>', '')
    initial_content = initial_content.replace('<h1 data-id="version">Version</h1>', '')
    current_messages.append(clean(initial_content.strip()))
    

    
    for comment in post['comments']:
        message = comment['comment'].strip()
        if not message:
            continue
            
        if comment['userName'] == assistant:
            if current_speaker == 'assistant':
                current_messages.append(clean(message))
            else:
                if current_messages:
                    if current_speaker == 'user':
                        messages.append({
                        "role": "user",
                        "content": ('\n'.join(current_messages))
                    })
                current_speaker = 'assistant'
                current_messages = [clean(message)]
        elif comment['userName'] == post['post_author']:
            if current_speaker == 'user':
                current_messages.append(clean(message))
            else:
                if current_messages:
                    if current_speaker == 'assistant':
                        messages.append({
                        "role": "assistant",
                        "content": ('\n'.join(current_messages))
                    })
                current_speaker = 'user'
                current_messages = [clean(message)]
    
    # Add any remaining messages
    if current_messages:
        if current_speaker == 'user':
            messages.append({
                        "role": "user",
                        "content": ('\n'.join(current_messages))
                    })
        else:
            messages.append({
                        "role": "assistant",
                        "content": ('\n'.join(current_messages))
                    })
    
    # Create conversation format
    if len(messages) > 1:
        conversation.append({
        "messages": messages[:-1] if len(messages)%2==1 else messages
        # "label": True
        })
        
    return conversation

def save_conversations(conversations, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)

# Usage
if __name__ == "__main__":
    directory_path = "./ScrapedData"
    output_file = "sft_conversations_forum.json"
    
    print(f"Processing directory: {directory_path}")
    conversations = process_directory(directory_path)
    print(f"Found {len(conversations)} valid conversations")
    
    save_conversations(conversations, output_file)
    print(f"Saved conversations to {output_file}")