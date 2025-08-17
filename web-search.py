"""
An MCP server providing tools for web search and content extraction.
"""

import asyncio
from copy import deepcopy
import os
from urllib.parse import quote, urlparse

import logging
import requests
import trafilatura
from trafilatura.settings import DEFAULT_CONFIG
from mcp.server.fastmcp import FastMCP
from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)

# Ensure trafilatura uses the correct configuration
my_config = deepcopy(DEFAULT_CONFIG)
my_config['DEFAULT']['DOWNLOAD_TIMEOUT'] = '5'
my_config['DEFAULT']['USER_AGENTS'] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 Edg/139.0.0.0"

# --- MCP Server Setup ---
mcp = FastMCP(
    name="WebSearchTools",
    #title="Web Search and Content Extraction Tools"
)

# --- Helper Functions ---

def query_search(query: str, max_results: int = 3) -> list[str]:
    """
    Performs a web search using a public API and returns a list of URLs.
    """
    if not os.getenv("SEARCH_URL"):
        logger.error("SEARCH_URL environment variable not set")
        raise ValueError("SEARCH_URL environment variable not set")

    search_url = f"{os.getenv('SEARCH_URL').strip('/')}/search?format=json&q={quote(query)}"
    try:
        response = requests.get(search_url, timeout=30)
        logger.info(f"Search URL: {search_url}")
        response.raise_for_status()
        data = response.json()
        logger.info("Search results: %s", data)
        results = data.get("results", [])
        # Return the top N URLs
        return [result.get("url") for result in results if result.get("url")][:max_results]
    except requests.exceptions.RequestException as e:
        logger.info(f"Search request failed for '{query}': {e}")
        return []
    except Exception as e:
        logger.info(f"An unexpected error occurred during search for '{query}': {e}")
        return []

def convert_seconds_to_words(seconds):
    seconds = int(seconds)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    time_parts = []
    if hours > 0:
        time_parts.append(f"{hours} hour{'s' if hours > 1 else ''}")
    if minutes > 0:
        time_parts.append(f"{minutes} minute{'s' if minutes > 1 else ''}")
    if seconds > 0:
        time_parts.append(f"{seconds} second{'s' if seconds > 1 else ''}")

    return ' '.join(time_parts)

def extract_youtube_transcript(url: str) -> str:
    """Extracts the transcript from a YouTube video."""
    try:
        video_id = None
        if "youtube.com/watch" in url:
            video_id = urlparse(url).query.split('v=')[1].split('&')[0]
        elif "youtu.be/" in url:
            video_id = url.split('/')[-1].split('?')[0]

        if not video_id:
            return "Error: Could not parse YouTube video ID from URL."

        video_title = None            
        channel_name = "Not Found" # Default value

        if os.getenv("YT_METADATA") is True or os.getenv("YT_METADATA") is None:
            r = requests.get(url)
            soup = BeautifulSoup(r.content, "html.parser")
            title_link = soup.find_all(name="title")[0]
            channel_name_tag = soup.find('link', itemprop='name')
            channel_name = channel_name_tag['content']
            video_title = title_link.text
            logger.info(f"Title: {video_title}")
            logger.info(f"Channel: {channel_name}")

        transcript_api = YouTubeTranscriptApi()
        transcript_details = transcript_api.fetch(video_id)
        
        transcript = "-----\n"
        transcript += f"{'Title: ' + video_title if video_title is not None else ''}\n"
        transcript += f"{'Channel: ' + channel_name if channel_name is not None else ''}\n"
        transcript += f"Video duration: {convert_seconds_to_words(transcript_details.snippets[-1].duration + transcript_details.snippets[-1].start)}\n"
        transcript += f"Language: {transcript_details.language}\n"
        transcript += f"Transcript: \n{' '.join([snippet.text for snippet in transcript_details])}\n-----"

        logger.info(transcript)
        return transcript
    except NoTranscriptFound:
        return "Error: No transcript available for this YouTube video."
    except Exception as e:
        return f"Error: Failed to extract YouTube transcript: {e}"

def extract_text_from_web(url: str) -> str:
    """Extracts main text content from a standard web page."""
    try:
        downloaded = trafilatura.fetch_url(url, no_ssl=True, config=my_config)
        if not downloaded:
            return "Error: Failed to download page content."
        
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=True, with_metadata=True)
        if not text:
            return "Error: Could not extract meaningful content from the page."
        return text
    except Exception as e:
        return f"Error: An exception occurred during text extraction: {e}"

# --- MCP Tools ---

@mcp.tool()
async def extract_page_content(url: str) -> str:
    """
    Extracts the main text content from a given URL.
    Supports standard web pages and YouTube video transcripts.

    Args:
        url: The full URL of the web page or YouTube video.

    Returns:
        The extracted text content or an error message.
    """
    print(f"Extracting text from URL: {url}")
    loop = asyncio.get_event_loop()
    
    # Run the appropriate synchronous extraction function in a background thread
    # to avoid blocking the async event loop.
    if "youtube.com" in url or "youtu.be" in url:
        text = await loop.run_in_executor(None, extract_youtube_transcript, url)
    else:
        text = await loop.run_in_executor(None, extract_text_from_web, url)

    # Return a truncated version if the text is very long to fit in context
    max_length = 32768
    if len(text) > max_length:
         return text[:max_length] + "\n... (content truncated)"
    return text

@mcp.tool()
async def web_search(query: str, max_results: int = 3) -> str:
    """
    Performs a web search for a given query, fetches content from the top
    results and returns them. 
    Best used for finding up-to-date, time-sensitive information that you are unsure about.

    Args:
        query: The search query string.
        max_results: The maximum number of search results to process (default: 3).

    Returns:
        A formatted string containing the content from the top search results,
        or a message indicating no results were found.
    """
    print(f"Performing web search for: '{query}'")
    loop = asyncio.get_event_loop()

    # Step 1: Get search result URLs
    try:
        search_urls = await loop.run_in_executor(None, query_search, query, max_results)
    except Exception as e:
        return f"Error during web search execution: {e}"

    if not search_urls:
        return "No relevant web search results found. Please try rephrasing the query."

    # Step 2: Extract content from each URL concurrently
    extraction_tasks = [extract_page_content(url) for url in search_urls]
    extracted_contents = await asyncio.gather(*extraction_tasks)

    # Step 3: Format the results into a single string for the LLM
    formatted_output = []
    has_content = False
    for i, (url, content) in enumerate(zip(search_urls, extracted_contents)):
        if content and not content.startswith("Error:"):
            has_content = True
            formatted_output.append(f"Source [{i+1}]\nContent: {content}\n")
        else:
            formatted_output.append(f"Source [{i+1}]: {url}\nContent: Could not extract content. ({content})\n")
    
    if not has_content:
         return "No usable content could be extracted from the web search results."

    return "---\n".join(formatted_output)

# --- Run the Server ---
if __name__ == "__main__":
    mcp.run(transport='stdio')