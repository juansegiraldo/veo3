import os
import time
import traceback
import base64
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
import io
import mimetypes
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Veo 3.1 Video Generator",
    page_icon="🎬",
    layout="wide"
)

# Initialize session state
if 'operation' not in st.session_state:
    st.session_state.operation = None
if 'generated_video' not in st.session_state:
    st.session_state.generated_video = None
if 'operation_status' not in st.session_state:
    st.session_state.operation_status = None

def validate_api_key():
    """Validate that API key is set"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("⚠️ GEMINI_API_KEY is not set. Please set it in your .env file or as an environment variable.")
        st.info("**Option 1:** Create a `.env` file in the project root with: `GEMINI_API_KEY=your_key_here`")
        st.info("**Option 2:** Set it in PowerShell: `$env:GEMINI_API_KEY='your_key_here'`")
        return None
    # Strip quotes if present (handles cases where .env file has quoted values)
    api_key = api_key.strip('"').strip("'")
    return api_key

def get_client():
    """Get Google GenAI client"""
    api_key = validate_api_key()
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception as e:
        st.error(f"Error initializing client: {str(e)}")
        return None

def get_mime_type(filename):
    """Get MIME type from filename"""
    mime_type, _ = mimetypes.guess_type(filename)
    if not mime_type:
        # Fallback for common image types
        ext = filename.lower().split('.')[-1]
        mime_map = {
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png',
            'gif': 'image/gif',
            'mp4': 'video/mp4',
            'mov': 'video/quicktime'
        }
        mime_type = mime_map.get(ext, 'application/octet-stream')
    return mime_type

def get_image_aspect_ratio(image):
    """Get the aspect ratio of an image as a string (e.g., '16:9', '9:16', '1:1')"""
    width, height = image.size
    ratio = width / height
    
    # Common aspect ratios with tolerance
    if abs(ratio - 16/9) < 0.1:
        return "16:9"
    elif abs(ratio - 9/16) < 0.1:
        return "9:16"
    elif abs(ratio - 1) < 0.1:
        return "1:1"
    elif abs(ratio - 4/3) < 0.1:
        return "4:3"
    elif abs(ratio - 3/4) < 0.1:
        return "3:4"
    else:
        # Return approximate ratio
        return f"{width}:{height}"

def enhance_prompt_for_aspect_ratio(prompt, images):
    """Enhance the prompt with instructions to handle non-16:9 images"""
    if not images:
        return prompt
    
    # Check if any image is not 16:9
    has_non_16_9 = False
    for img in images:
        img.seek(0)
        image = Image.open(img)
        aspect = get_image_aspect_ratio(image)
        if aspect != "16:9":
            has_non_16_9 = True
            break
        img.seek(0)  # Reset for later use
    
    if has_non_16_9:
        # Concise instruction to preserve image proportions without stretching
        system_instruction = (
            "Preserve reference image proportions. Do not stretch. Extend frame to 16:9 naturally."
        )
        return f"{system_instruction}\n\n{prompt}"
    
    return prompt

def upload_file_to_api(client, uploaded_file):
    """Upload a file to the API and return the file object"""
    try:
        file_data = uploaded_file.read()
        # Create a BytesIO object from the file data and reset to start
        file_stream = io.BytesIO(file_data)
        file_stream.seek(0)
        
        # Determine MIME type from file extension
        mime_type = get_mime_type(uploaded_file.name)
        
        # Upload using file parameter with config for display name and mime type
        file_obj = client.files.upload(
            file=file_stream,
            config={
                'display_name': uploaded_file.name,
                'mime_type': mime_type
            }
        )
        return file_obj
    except Exception as e:
        st.error(f"Error uploading file: {str(e)}")
        return None

def create_video_config(aspect_ratio, resolution, duration, negative_prompt=None, reference_images=None):
    """Create GenerateVideosConfig from parameters"""
    # Parse duration (remove 's' suffix if present)
    duration_seconds = int(duration.replace('s', ''))
    
    # Try to create config with types, fallback to dict if types don't exist
    try:
        # Parse aspect ratio
        if aspect_ratio == "16:9":
            aspect_ratio_enum = types.AspectRatio.ASPECT_RATIO_16_9
        else:
            aspect_ratio_enum = types.AspectRatio.ASPECT_RATIO_9_16
        
        # Parse resolution
        if resolution == "720p":
            resolution_enum = types.Resolution.RESOLUTION_720P
        else:
            resolution_enum = types.Resolution.RESOLUTION_1080P
        
        config = types.GenerateVideosConfig(
            aspect_ratio=aspect_ratio_enum,
            resolution=resolution_enum,
            duration_seconds=duration_seconds
        )
        
        if negative_prompt:
            config.negative_prompt = negative_prompt
        
        if reference_images:
            config.reference_images = reference_images
        
        return config
    except (AttributeError, TypeError):
        # Fallback to dict-based config if types don't exist
        config = {
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration_seconds": duration_seconds
        }
        if negative_prompt:
            config["negative_prompt"] = negative_prompt
        if reference_images:
            config["reference_images"] = reference_images
        return config

def poll_operation(client, operation):
    """Poll operation status until complete"""
    status_placeholder = st.empty()
    progress_bar = st.progress(0)
    
    while not operation.done:
        status_placeholder.info(f"⏳ Waiting for video generation to complete... (This may take 11 seconds to 6 minutes)")
        time.sleep(10)
        try:
            operation = client.operations.get(operation)
            st.session_state.operation_status = "processing"
        except Exception as e:
            status_placeholder.error(f"Error checking operation status: {str(e)}")
            return None
    
    status_placeholder.success("✅ Video generation complete!")
    progress_bar.progress(100)
    return operation

def handle_generated_video(client, operation, filename_prefix="veo_video"):
    """Handle the completed video generation operation and display/download the video"""
    try:
        # Check if generated_videos is available
        if not operation.response:
            st.error("❌ Video generation completed but no response was returned.")
            st.info("This may be an API issue. Please try again.")
            return False
            
        if not operation.response.generated_videos:
            # Build informative error message
            error_msg = "❌ Video generation completed but no video was returned."
            
            # Check for various error/filter reasons
            filtered_reasons = None
            if hasattr(operation, 'error') and operation.error:
                error_msg += f"\n\n**Error:** {operation.error}"
            if hasattr(operation.response, 'error') and operation.response.error:
                error_msg += f"\n\n**Response error:** {operation.response.error}"
            if hasattr(operation.response, 'rai_media_filtered_reasons') and operation.response.rai_media_filtered_reasons:
                filtered_reasons = operation.response.rai_media_filtered_reasons
                error_msg += f"\n\n**Content filtered:** {filtered_reasons}"
            if hasattr(operation.response, 'rai_media_filtered_count') and operation.response.rai_media_filtered_count:
                error_msg += f"\n\n**Filtered count:** {operation.response.rai_media_filtered_count}"
            
            st.error(error_msg)
            
            # Provide specific guidance based on error type
            if filtered_reasons:
                # Check if it's an audio error
                filtered_str = str(filtered_reasons)
                if 'audio' in filtered_str.lower():
                    st.warning("🔊 **Audio Processing Issue:** The video generation failed due to an audio processing problem. This can happen due to safety filters or processing issues. Try:\n- Simplifying your prompt\n- Removing any special characters or complex instructions\n- Using a shorter, more direct prompt")
                else:
                    st.info("💡 **Possible causes:**\n- Content was filtered due to safety policies\n- Prompt may contain restricted content\n- API quota or account issues\n\nTry modifying your prompt or using different reference images.")
            else:
                st.info("💡 **Possible causes:**\n- Content was filtered due to safety policies\n- Prompt may contain restricted content\n- API quota or account issues\n\nTry modifying your prompt or using different reference images.")
            
            # Show full response for debugging (safely)
            with st.expander("🔍 Debug: Full Response"):
                try:
                    # Try to convert to dict if possible
                    if hasattr(operation.response, '__dict__'):
                        import json
                        response_dict = {}
                        for key, value in operation.response.__dict__.items():
                            try:
                                # Try to serialize the value
                                json.dumps(value)
                                response_dict[key] = value
                            except (TypeError, ValueError):
                                response_dict[key] = str(value)
                        st.json(response_dict)
                    else:
                        # Fallback to string representation
                        st.code(str(operation.response), language='text')
                except Exception as debug_error:
                    st.code(f"Error displaying response: {str(debug_error)}\n\nRaw response: {str(operation.response)}", language='text')
            return False
        
        generated_video = operation.response.generated_videos[0]
        st.session_state.generated_video = generated_video
        
        # Download and display video
        video_bytes = None
        try:
            video_data = client.files.download(file=generated_video.video)
            # If download returns bytes, use directly
            if isinstance(video_data, bytes):
                video_bytes = video_data
            else:
                # If it's a file object, read it
                video_bytes = video_data.read() if hasattr(video_data, 'read') else video_data
        except Exception as download_error:
            # Fallback: try to get video URI or use the video object directly
            if hasattr(generated_video.video, 'uri'):
                st.video(generated_video.video.uri)
                st.success("✅ Video displayed from URI")
                return True
            else:
                raise download_error
        
        if video_bytes:
            st.video(video_bytes)
            
            # Download button
            st.download_button(
                label="📥 Download Video",
                data=video_bytes,
                file_name=f"{filename_prefix}_{int(time.time())}.mp4",
                mime="video/mp4",
                use_container_width=True
            )
            return True
            
    except Exception as e:
        st.error(f"Error retrieving video: {str(e)}")
        st.code(traceback.format_exc())
        return False

def main():
    st.title("🎬 Veo 3.1 Video Generator")
    st.markdown("Generate high-fidelity videos with audio using Google's Veo 3.1 model")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_option = st.selectbox(
            "Model",
            ["veo-3.1-generate-preview", "veo-3.1-fast-generate-preview"],
            help="Veo 3.1 Preview: Standard quality. Veo 3.1 Fast: Optimized for speed."
        )
        
        # Aspect ratio
        aspect_ratio = st.radio(
            "Aspect ratio",
            ["16:9", "9:16"],
            horizontal=True,
            help="16:9 for landscape, 9:16 for portrait"
        )
        
        # Video duration
        video_duration = st.selectbox(
            "Video duration",
            ["4s", "6s", "8s"],
            index=2,  # Default to 8s
            help="Length of the generated video"
        )
        
        # Frame rate (info only, fixed at 24fps)
        st.info("📹 Frame rate: 24 fps (fixed for Veo 3.1)")
        
        # Output resolution
        output_resolution = st.selectbox(
            "Output resolution",
            ["720p", "1080p"],
            help="Resolution of the generated video. 1080p only available for 8s duration."
        )
        
        # Negative prompt
        negative_prompt = st.text_area(
            "Negative prompt",
            height=100,
            help="Specify what you want to avoid in the generated video"
        )
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📝 Text to Video", "🖼️ Image to Video", "🔧 Advanced"])
    
    with tab1:
        st.subheader("Text to Video Generation")
        prompt = st.text_area(
            "Enter your prompt",
            height=150,
            placeholder="Example: A close up of two people staring at a cryptic drawing on a wall, torchlight flickering. A man murmurs, 'This must be it. That's the secret code.'"
        )
        
        if st.button("🎬 Generate Video", type="primary", use_container_width=True):
            if not prompt:
                st.warning("Please enter a prompt")
            else:
                client = get_client()
                if client:
                    try:
                        with st.spinner("Starting video generation..."):
                            # Prepare generation config
                            config = create_video_config(
                                aspect_ratio, 
                                output_resolution, 
                                video_duration,
                                negative_prompt if negative_prompt else None
                            )
                            
                            # Start generation
                            operation = client.models.generate_videos(
                                model=model_option,
                                prompt=prompt,
                                config=config
                            )
                            
                            st.session_state.operation = operation
                            
                            # Poll for completion
                            operation = poll_operation(client, operation)
                            
                            if operation and operation.done:
                                handle_generated_video(client, operation, "veo_video")
                    except Exception as e:
                        st.error(f"Error generating video: {str(e)}")
    
    with tab2:
        st.subheader("Image to Video Generation")
        st.info("Upload up to 3 reference images as assets to guide the video generation (e.g., objects, styles, characters). Images of any aspect ratio are accepted - the model will preserve proportions and intelligently extend to 16:9 without stretching.")
        
        uploaded_images = st.file_uploader(
            "Upload reference images (up to 3)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help="Upload 1-3 reference images that will be used as assets in the generated video"
        )
        
        if uploaded_images:
            if len(uploaded_images) > 3:
                st.warning("⚠️ Maximum 3 images allowed. Only the first 3 will be used.")
                uploaded_images = uploaded_images[:3]
            
            # Display uploaded images
            cols = st.columns(len(uploaded_images))
            for idx, img in enumerate(uploaded_images):
                with cols[idx]:
                    image = Image.open(img)
                    st.image(image, caption=f"Image {idx + 1}", use_container_width=True)
        
        prompt = st.text_area(
            "Enter your prompt",
            height=150,
            placeholder="Example: Panning wide shot of a calico kitten sleeping in the sunshine"
        )
        
        # Show requirements and image aspect ratio info
        if uploaded_images:
            st.info("📋 **Reference image requirements:** 8s duration, standard model (not fast)")
            if aspect_ratio != "16:9":
                st.warning("⚠️ Reference images work best with 16:9 aspect ratio. The output will be 16:9.")
            
            # Check and display image aspect ratios
            image_aspects = []
            for img in uploaded_images:
                img.seek(0)
                image = Image.open(img)
                aspect = get_image_aspect_ratio(image)
                image_aspects.append(aspect)
                img.seek(0)
            
            non_16_9_images = [asp for asp in image_aspects if asp != "16:9"]
            if non_16_9_images:
                st.info(f"🖼️ **Image aspect ratios detected:** {', '.join(image_aspects)}. "
                       f"Images will be preserved without stretching. The model will intelligently extend the frame to 16:9.")
            
            if video_duration != "8s":
                st.warning("⚠️ Reference images require 8s duration. This will be set automatically.")
            if "fast" in model_option:
                st.warning("⚠️ Reference images require the standard model (not fast). Standard model will be used.")
        
        if st.button("🎬 Generate Video from Images", type="primary", use_container_width=True):
            if not prompt:
                st.warning("Please enter a prompt")
            elif not uploaded_images:
                st.warning("Please upload at least one image")
            else:
                client = get_client()
                if client:
                    try:
                        with st.spinner("Preparing images and starting video generation..."):
                            # Create reference images with raw bytes
                            reference_images_list = []
                            for img in uploaded_images:
                                # Reset file pointer for each image
                                img.seek(0)
                                file_data = img.read()
                                mime_type = get_mime_type(img.name)
                                
                                # Create Image object with raw bytes (SDK uses snake_case)
                                image_obj = types.Image(
                                    image_bytes=file_data,
                                    mime_type=mime_type
                                )
                                
                                # Create VideoGenerationReferenceImage
                                ref_image = types.VideoGenerationReferenceImage(
                                    image=image_obj,
                                    reference_type="asset"
                                )
                                reference_images_list.append(ref_image)
                            
                            if not reference_images_list:
                                st.error("Failed to prepare images")
                                return
                            
                            # Enhance prompt with instructions for non-16:9 images
                            enhanced_prompt = enhance_prompt_for_aspect_ratio(prompt, uploaded_images)
                            
                            # Reference images require: standard model, 8s duration, 16:9 aspect ratio
                            ref_model = "veo-3.1-generate-preview"  # Must use standard model, not fast
                            
                            # Build config with types (SDK handles conversion to API format)
                            config = types.GenerateVideosConfig(
                                aspect_ratio="16:9",
                                duration_seconds=8,
                                reference_images=reference_images_list
                            )
                            
                            if output_resolution == "1080p":
                                config.resolution = "1080p"
                            else:
                                config.resolution = "720p"
                            
                            if negative_prompt:
                                config.negative_prompt = negative_prompt
                            
                            # Start generation with enhanced prompt
                            operation = client.models.generate_videos(
                                model=ref_model,
                                prompt=enhanced_prompt,
                                config=config
                            )
                            
                            st.session_state.operation = operation
                            
                            # Poll for completion
                            operation = poll_operation(client, operation)
                            
                            if operation and operation.done:
                                handle_generated_video(client, operation, "veo_video")
                    except Exception as e:
                        st.error(f"Error generating video: {str(e)}")
    
    with tab3:
        st.subheader("Advanced Features")
        
        feature_option = st.radio(
            "Select feature",
            ["Video Extension", "Frame-Specific Generation"],
            help="Video Extension: Extend a previously generated Veo video. Frame-Specific: Generate video between two frames."
        )
        
        if feature_option == "Video Extension":
            st.info("Upload a previously generated Veo video to extend it")
            uploaded_video = st.file_uploader(
                "Upload Veo video to extend",
                type=["mp4", "mov"],
                help="Must be a video previously generated by Veo"
            )
            
            if uploaded_video:
                st.video(uploaded_video)
            
            prompt = st.text_area(
                "Enter extension prompt (optional)",
                height=100,
                placeholder="Describe how you want to extend the video"
            )
            
            if st.button("🎬 Extend Video", type="primary", use_container_width=True):
                if not uploaded_video:
                    st.warning("Please upload a Veo video to extend")
                else:
                    client = get_client()
                    if client:
                        try:
                            with st.spinner("Uploading video and starting extension..."):
                                # Upload video to API
                                video_file = upload_file_to_api(client, uploaded_video)
                                
                                if not video_file:
                                    st.error("Failed to upload video")
                                    return
                                
                                # Prepare generation config
                                config = create_video_config(
                                    aspect_ratio, 
                                    output_resolution, 
                                    video_duration,
                                    negative_prompt if negative_prompt else None
                                )
                                
                                # Start video extension
                                # Note: Video extension may use different API structure
                                try:
                                    operation = client.models.generate_videos(
                                        model=model_option,
                                        video=video_file,
                                        prompt=prompt if prompt else None,
                                        config=config
                                    )
                                except TypeError:
                                    # Alternative API structure for video extension
                                    operation = client.models.generate_videos(
                                        model=model_option,
                                        video=video_file,
                                        config=config
                                    )
                                
                                st.session_state.operation = operation
                                
                                # Poll for completion
                                operation = poll_operation(client, operation)
                                
                                if operation and operation.done:
                                    handle_generated_video(client, operation, "veo_extended")
                        except Exception as e:
                            st.error(f"Error extending video: {str(e)}")
        
        else:  # Frame-Specific Generation
            st.info("Upload first and last frames to generate a video between them")
            
            col1, col2 = st.columns(2)
            
            with col1:
                first_frame = st.file_uploader(
                    "First frame",
                    type=["png", "jpg", "jpeg"],
                    help="The starting frame of the video"
                )
                if first_frame:
                    image = Image.open(first_frame)
                    st.image(image, caption="First Frame", use_container_width=True)
            
            with col2:
                last_frame = st.file_uploader(
                    "Last frame",
                    type=["png", "jpg", "jpeg"],
                    help="The ending frame of the video"
                )
                if last_frame:
                    image = Image.open(last_frame)
                    st.image(image, caption="Last Frame", use_container_width=True)
            
            prompt = st.text_area(
                "Enter your prompt (optional)",
                height=100,
                placeholder="Describe the motion or transition between frames"
            )
            
            if st.button("🎬 Generate Video from Frames", type="primary", use_container_width=True):
                if not first_frame or not last_frame:
                    st.warning("Please upload both first and last frames")
                else:
                    client = get_client()
                    if client:
                        try:
                            with st.spinner("Uploading frames and starting video generation..."):
                                # Upload frames to API
                                first_file = upload_file_to_api(client, first_frame)
                                last_file = upload_file_to_api(client, last_frame)
                                
                                if not first_file or not last_file:
                                    st.error("Failed to upload frames")
                                    return
                                
                                # Prepare generation config
                                config = create_video_config(
                                    aspect_ratio, 
                                    output_resolution, 
                                    video_duration,
                                    negative_prompt if negative_prompt else None
                                )
                                
                                # Start frame-specific generation
                                # Note: Frame-specific generation may use different API structure
                                try:
                                    operation = client.models.generate_videos(
                                        model=model_option,
                                        first_frame=first_file,
                                        last_frame=last_file,
                                        prompt=prompt if prompt else None,
                                        config=config
                                    )
                                except TypeError:
                                    # Alternative API structure
                                    operation = client.models.generate_videos(
                                        model=model_option,
                                        first_frame=first_file,
                                        last_frame=last_file,
                                        config=config
                                    )
                                
                                st.session_state.operation = operation
                                
                                # Poll for completion
                                operation = poll_operation(client, operation)
                                
                                if operation and operation.done:
                                    handle_generated_video(client, operation, "veo_frames")
                        except Exception as e:
                            st.error(f"Error generating video: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("**Note:** Generated videos are stored on the server for 2 days. Download your video to keep it permanently.")
    st.markdown("**Limitations:** Request latency: Min 11 seconds, Max 6 minutes (during peak hours)")

if __name__ == "__main__":
    main()

